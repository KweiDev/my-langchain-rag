"""Run the pre-upload regression and live RAG acceptance checks."""

import argparse
import hashlib
import json
import re
import secrets
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qsl, urlencode, urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "evaluation/cache/release_acceptance"
ROOT_FILES = {
    ".env.example", ".gitignore", "LICENSE", "README.md", "pyproject.toml",
    "pytest.ini", "requirements.txt", "requirements-dev.txt",
}
RELEASE_DIRS = {"config", "docs", "scripts", "src", "tests"}
REQUIRED_FIXTURES = {
    "evaluation/fixtures/manual/sample_manual.pdf",
    "evaluation/fixtures/manual/sample_query.json",
    *(f"evaluation/fixtures/document_visibility/{name}.txt"
      for name in ("private_a", "private_b", "private_c", "public_a")),
}
KEY_PATTERN = re.compile(rb"(?<![\w-])(?:rag_[A-Za-z0-9_-]{35,}|sk-[A-Za-z0-9_-]{20,})(?![\w-])")


class AcceptanceError(Exception):
    """An actionable acceptance failure safe to show in the report."""


def git_paths(*args):
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, check=True,
    )
    return {Path(name.decode("utf-8")) for name in result.stdout.split(b"\0") if name}


def release_files():
    paths = git_paths("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    staged = git_paths("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    present = {path for path in paths if (ROOT / path).exists() or (ROOT / path).is_symlink()}
    issues = []
    for path in sorted(present | staged):
        source = ROOT / path
        if path.as_posix() not in ROOT_FILES and (
            path.as_posix() not in REQUIRED_FIXTURES
            and (path.parts[0] not in RELEASE_DIRS or path.suffix not in {".py", ".md"})
        ):
            issues.append(f"Unexpected release file: {path.as_posix()}")
        elif path in present and (
            not source.is_file() or source.resolve() != source or source.is_symlink()
        ):
            issues.append(f"Non-regular release file: {path.as_posix()}")
        elif path.suffix != ".pdf":
            if path in present and KEY_PATTERN.search(source.read_bytes()):
                issues.append(f"Possible API key in worktree file: {path.as_posix()}")
            if path in staged:
                content = subprocess.run(
                    ["git", "show", f":{path.as_posix()}"], cwd=ROOT, capture_output=True,
                    check=True,
                ).stdout
                if KEY_PATTERN.search(content):
                    issues.append(f"Possible API key in staged file: {path.as_posix()}")
    missing = (ROOT_FILES | REQUIRED_FIXTURES) - {path.as_posix() for path in present}
    issues.extend(f"Missing required release file: {name}" for name in sorted(missing))
    if issues:
        raise AcceptanceError("\n".join(issues))
    return sorted(present)


def offline_checks(directory, steps):
    files = release_files()
    steps["release_files"] = {"status": "PASS", "count": len(files)}
    print(f"[PASS] Release file inventory ({len(files)} files)", flush=True)
    log_path = directory / "offline.log"
    with TemporaryDirectory(prefix="rag-release-source-") as temp, log_path.open("w", encoding="utf-8") as log:
        snapshot = Path(temp)
        for path in files:
            target = snapshot / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / path, target)
        commands = {
            "dependencies": ["-m", "pip", "install", "--dry-run", "--no-index",
                             "--disable-pip-version-check", "-q", "-r", "requirements-dev.txt"],
            "regression": ["-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "--basetemp", str(snapshot / ".pytest-tmp")],
        }
        for label, command in commands.items():
            print(f"[RUN] {label}", flush=True)
            log.write(f"\n[{label}]\n")
            log.flush()
            result = subprocess.run(
                [sys.executable, "-X", "utf8", "-B", *command], cwd=snapshot, stdout=log,
                stderr=subprocess.STDOUT,
            )
            steps[label] = {"status": "PASS" if result.returncode == 0 else "FAIL",
                            "exit_code": result.returncode, "log": log_path.name}
            if result.returncode:
                hint = (" Install requirements-dev.txt in the current Python environment if dependencies are missing."
                        if label == "dependencies" else "")
                raise AcceptanceError(f"{label} failed. See {log_path}.{hint}")
            print(f"[PASS] {label}", flush=True)
    match = re.search(r"^\d+ passed[^\r\n]*", log_path.read_text(encoding="utf-8", errors="replace"), re.M)
    if match:
        steps["regression"]["summary"] = match.group()
        print(match.group(), flush=True)


def test_redis_url(url, database):
    from redis.connection import parse_url

    parts = urlsplit(url)
    if parts.scheme not in {"redis", "rediss"}:
        raise AcceptanceError("Acceptance requires a standalone Redis TCP URL in REDIS_URL.")
    if parse_url(url).get("db", 0) == database:
        raise AcceptanceError("Choose a --redis-db different from the database configured in REDIS_URL.")
    query = [(key, value) for key, value in parse_qsl(parts.query) if key != "db"]
    return parts._replace(path=f"/{database}", query=urlencode(query)).geturl()


def cleanup_test_keys(redis, principals):
    from src.cache.redis_cache import RedisCache

    scopes = {scope for user in principals.values() for scope in (user.scope, user.public_scope)}
    prefixes = [RedisCache._keys(scope)[0].removesuffix("state") for scope in scopes]
    removed = 0
    for prefix in prefixes:
        keys = list(redis.scan_iter(match=prefix + "*"))
        if keys:
            removed += redis.unlink(*keys)
        if next(redis.scan_iter(match=prefix + "*"), None) is not None:
            raise AcceptanceError("Redis still contains keys created by the test run.")
    return removed


def check_summary(report, relative_path):
    return {
        "status": report["decision"],
        "passed_checks": sum(report["checks"].values()),
        "executed_checks": len(report["checks"]),
        "failed_checks": [name for name, passed in report["checks"].items() if not passed],
        "report": relative_path,
    }


def live_checks(args, directory, steps):
    sys.path.insert(0, str(ROOT))

    from fastapi.testclient import TestClient
    from redis.exceptions import RedisError

    from config.settings import load_runtime_settings
    from redis import Redis
    from scripts.evaluate_document_visibility import run_test as check_visibility
    from scripts.evaluate_manual_rag import run_test as check_pdf
    from src.main import create_app
    from src.security.auth import Principal

    if not args.env_file.is_file():
        raise AcceptanceError(f"Create {args.env_file} from .env.example and configure your LLM.")
    run_id = uuid4().hex
    principals = {"A": Principal(run_id, "alice"), "B": Principal(run_id, "bob"),
                  "C": Principal(run_id + "-other", "carol")}
    keys = {user: "rag_" + secrets.token_urlsafe(32) for user in principals}
    registry = {hashlib.sha256(keys[user].encode()).hexdigest():
                {"tenant_id": principal.tenant_id, "user_id": principal.user_id}
                for user, principal in principals.items()}

    with TemporaryDirectory(prefix="rag-release-chroma-") as chroma:
        try:
            settings = load_runtime_settings(
                args.env_file, chroma_host=None, chroma_persist_dir=chroma, auth_api_keys=registry,
            )
        except ValueError as exc:
            raise AcceptanceError(str(exc)) from None
        if urlsplit(settings.openai_base_url).hostname == "api.example.com":
            raise AcceptanceError("Replace the example OPENAI_BASE_URL with your LLM endpoint.")
        steps["llm_configuration"] = {
            "status": "PASS", "api_format": settings.generation_api_format, "model": settings.generation_model,
        }
        url = test_redis_url(settings.redis_url, args.redis_db)
        settings = settings.model_copy(update={"redis_url": url})
        with Redis.from_url(url, decode_responses=True, socket_connect_timeout=settings.redis_timeout_seconds,
                            socket_timeout=settings.redis_timeout_seconds) as redis:
            try:
                redis.ping()
                if redis.dbsize() != 0:
                    raise AcceptanceError(
                        f"Redis DB {args.redis_db} is in use. Choose an empty --redis-db."
                    )
            except RedisError as exc:
                raise AcceptanceError(
                    f"Redis DB {args.redis_db} is unavailable ({type(exc).__name__}). "
                    "Check REDIS_URL and choose an available empty --redis-db."
                ) from None
            steps["redis_preflight"] = {"status": "PASS", "database": args.redis_db}
            try:
                with TestClient(create_app(settings), raise_server_exceptions=False) as api:
                    anon = api.get("/metrics")
                    invalid = api.get("/metrics", headers={"X-API-Key": "invalid-release-key"})
                    authorized = api.get("/metrics", headers={"X-API-Key": keys["A"]})
                    statuses = [response.status_code for response in (anon, invalid, authorized)]
                    passed = statuses == [401, 401, 200]
                    steps["authentication"] = {"status": "PASS" if passed else "FAIL",
                                               "http_statuses": statuses}
                    if not passed:
                        raise AcceptanceError(f"API authentication check failed with statuses {statuses}.")

                    api.headers["X-API-Key"] = keys["A"]
                    try:
                        pdf = check_pdf(api, directory=directory / "manual")
                    finally:
                        del api.headers["X-API-Key"]
                    steps["manual_pdf"] = check_summary(pdf, "manual/report.json")
                    cold = pdf["responses"].get("cold", {}).get("body", {})
                    trace = cold.get("correction_trace") or {}
                    steps["manual_pdf"]["usage"] = {
                        name: trace.get(name) for name in ("llm_calls", "input_tokens", "output_tokens")
                    }
                    if pdf["decision"] != "PASS":
                        raise AcceptanceError("PDF acceptance failed. See manual/report.json.")

                    visibility = check_visibility(
                        api, redis, keys, principals, directory / "visibility", "RELEASE-" + run_id[:12],
                    )
                    steps["visibility"] = check_summary(visibility, "visibility/report.json")
                    steps["visibility"]["usage"] = visibility["usage_totals"]
                    if visibility["decision"] != "PASS" or not visibility["cross_tenant_tested"]:
                        raise AcceptanceError("Visibility acceptance failed. See visibility/report.json.")
            finally:
                try:
                    removed = cleanup_test_keys(redis, principals)
                    steps["redis_cleanup"] = {"status": "PASS", "removed_keys": removed}
                except (RedisError, AcceptanceError):
                    steps["redis_cleanup"] = {"status": "FAIL"}
                    raise AcceptanceError("Could not verify cleanup of the test run's Redis keys.") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--redis-db", type=int, default=15, help="Empty standalone Redis database (default: 15)")
    parser.add_argument("--offline", action="store_true", help="Run file, dependency and regression checks only")
    args = parser.parse_args()
    if args.redis_db < 1:
        parser.error("--redis-db must be at least 1")

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    directory = OUTPUT / f"{stamp}-{uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    report = {"status": "FAIL", "mode": "offline" if args.offline else "live", "steps": {}}
    try:
        offline_checks(directory, report["steps"])
        if args.offline:
            report["status"] = "OFFLINE_PASS"
        else:
            live_checks(args, directory, report["steps"])
            report["status"] = "PASS"
    except AcceptanceError as exc:
        report["error"] = str(exc)
    except KeyboardInterrupt:
        report["error"] = "Test interrupted."
    except Exception as exc:
        report["error"] = f"Unexpected {type(exc).__name__}. Check the last step in the terminal and subreports."
    finally:
        path = directory / "report.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        if report.get("error"):
            print(report["error"], file=sys.stderr, flush=True)
        print(f"{report['status']} | {path}", flush=True)
    return int(report["status"] == "FAIL")


if __name__ == "__main__":
    sys.exit(main())
