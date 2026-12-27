"""Live acceptance test for private and tenant-public file visibility."""

import argparse
import getpass
import json
import os
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import httpx
from dotenv import dotenv_values
from redis.exceptions import RedisError

from redis import Redis

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import RUNTIME_ENV_FILE, load_runtime_settings
from src.cache.redis_cache import RedisCache
from src.generation.evidence import claim_citations
from src.security.auth import ApiKeyRegistry

OUTPUT = ROOT / "evaluation/cache/chinese_industrial/reports/document_visibility"
FIXTURES = ROOT / "evaluation/fixtures/document_visibility"


def contains_pressure(text, pressure):
    return bool(re.search(rf"(?<![\d.]){pressure}(?:\.0+)?\s*(?:kpa|千帕)", text, re.IGNORECASE))


def answer_checks(result, document, pressure, foreign_pressure):
    chunk_ids = set(document["chunk_ids"])
    sources = {source["id"]: source for source in result["sources"]}
    citations = [citation for claim in result["claims"] for citation in claim_citations(claim)]
    return {
        "correct_answer": not result["abstained"] and contains_pressure(result["answer"], pressure)
        and not contains_pressure(result["answer"], foreign_pressure),
        "candidate_scope": bool(result["candidate_ids"]) and set(result["candidate_ids"]) <= chunk_ids,
        "retrieved_scope": bool(result["retrieved_ids"]) and set(result["retrieved_ids"]) <= chunk_ids,
        "source_binding": bool(sources) and set(sources) <= chunk_ids and all(
            source["metadata"]["document_id"] == document["document_id"] for source in sources.values()
        ),
        "literal_citations": bool(citations) and any(contains_pressure(citation["quote"], pressure) for citation in citations) and all(
            citation["source_id"] in sources and bool(citation["quote"].strip())
            and citation["quote"] in sources[citation["source_id"]]["text"] for citation in citations
        ),
    }


def inaccessible(result):
    return result["abstained"] and not result["cached"] and all(
        not result[field] for field in ("sources", "claims", "candidate_ids", "retrieved_ids")
    )


def run_test(api, redis, keys, principals, directory, prefix):
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "report.json"
    report = {"decision": "RUNNING", "checks": {}, "requests": {}, "queries": {}, "cache_keys": {},
              "documents": {}, "cleanup": {}, "errors": [],
              "users": {user: {"tenant_id": principal.tenant_id, "user_id": principal.user_id}
                        for user, principal in principals.items()}}
    documents = report["documents"]
    headers = {user: {"X-API-Key": key} for user, key in keys.items()}
    specs = {"private_a": ("A", "private", 42), "private_b": ("B", "private", 65), "public_a": ("A", "public", 88)}
    if "C" in keys:
        specs["private_c"] = ("C", "private", 99)

    def save():
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    def check(name, passed):
        report["checks"][name] = bool(passed)
        print(f"{'PASS' if passed else 'FAIL'} {name}", flush=True)
        save()
        if not passed:
            raise ValueError(f"Check failed: {name}")

    def request(label, method, endpoint, user=None, expected=200, **kwargs):
        print(f"[{label}] {method} {endpoint}", flush=True)
        start = perf_counter()
        response = api.request(method, endpoint, headers=headers.get(user), **kwargs)
        try:
            body = response.json()
        except ValueError:
            body = {"non_json_response": True}
        report["requests"][label] = {"status_code": response.status_code,
                                      "elapsed_ms": (perf_counter() - start) * 1000, "response": body}
        save()
        if response.status_code != expected:
            raise ValueError(f"{label}: HTTP {response.status_code}; expected {expected}")
        return body

    def number(name):
        return prefix + "-" + name.upper().replace("_", "-")

    def upload(name):
        user, visibility, pressure = specs[name]
        file = directory / (number(name) + ".txt")
        file.write_bytes((FIXTURES / f"{name}.txt").read_bytes())
        # The original principal owns the document; visibility is a separate form field.
        upload_headers = {**headers[user], "Idempotency-Key": number(name)}
        files = {"file": (file.name, file.read_bytes(), "text/plain")}
        data = {"document_number": number(name), "document_title": number(name), "visibility": visibility}
        label = name + "_upload"
        report["cleanup"][name] = {"status": "upload_started", "idempotency_key": number(name)}
        save()
        start = perf_counter()
        try:
            response = api.post("/ingest/file", headers=upload_headers, data=data, files=files)
        except httpx.TransportError:
            response = api.post("/ingest/file", headers=upload_headers, data=data, files=files)
        body = response.json()
        report["requests"][label] = {"status_code": response.status_code,
                                      "elapsed_ms": (perf_counter() - start) * 1000, "response": body}
        if body.get("document_id"):
            documents[name] = body
            report["cleanup"][name]["status"] = "pending"
        check(label, response.status_code == 200 and body.get("status") == "success"
              and body.get("visibility") == visibility and bool(body.get("chunk_ids")))

    def ask(user, name, label, *, pressure=None, cached=False, use_cache=True):
        result = request(label, "POST", "/query", user=user,
                         json={"query": f"仅依据文件编号为 {number(name)} 的资料，校验设备的校验压力是多少？",
                               "top_k": 5, "use_cache": use_cache})
        trace = result.get("correction_trace") or {}
        report["queries"][label] = {"answer": result["answer"], "cached": result["cached"],
                                    "abstained": result["abstained"], "latency_ms": result["latency_ms"],
                                    **{field: 0 if result["cached"] else trace.get(field)
                                       for field in ("llm_calls", "input_tokens", "output_tokens")}}
        print(f"  {result['answer']} | cached={result['cached']} | {result['latency_ms']:.2f} ms", flush=True)
        if pressure is None:
            check(label + "_inaccessible", inaccessible(result) and trace.get("llm_calls") == 0)
        else:
            forbidden = 65 if pressure == 42 else 42
            for name_check, value in answer_checks(result, documents[name], pressure, forbidden).items():
                check(label + "_" + name_check, value)
            check(label + "_no_other_fixture_pressure", not any(contains_pressure(result["answer"], other)
                                                                for _, _, other in specs.values() if other != pressure))
            check(label + "_cache_status", result["cached"] == cached)
            if not cached:
                check(label + "_llm_called", (trace.get("llm_calls") or 0) > 0)
        return result

    def cached_keys(user, name):
        # Inspect only this user's registered answer keys, retaining only results
        # that cite the run's unique test document. The verifier never deletes keys.
        index = RedisCache._index(principals[user].scope)
        document_id = documents[name]["document_id"]
        found = []
        for key, _ in redis.zscan_iter(index):
            payload = redis.hget(key, "payload")
            if payload and any(source["metadata"]["document_id"] == document_id for source in json.loads(payload)["sources"]):
                found.append(key)
        report["cache_keys"][user + ":" + name] = found
        check(user + "_" + name + "_physical_cache_exists", bool(found))
        return found

    def gone(cache_keys):
        return all(not redis.exists(key) for key in cache_keys)

    def remain(cache_keys):
        return all(redis.exists(key) for key in cache_keys)

    def delete(name):
        user = specs[name][0]
        body = request(name + "_delete", "DELETE", "/documents/" + documents[name]["document_id"], user=user)
        if body.get("status") != "success":
            raise ValueError(f"Deletion failed: {name}")
        report["cleanup"][name]["status"] = "deleted"
        save()

    save()
    completed = False
    try:
        ready = request("ready", "GET", "/ready")
        check("ready", ready.get("status") == "ready" and ready.get("cache_ready") is True and redis.ping())
        for user in keys:
            request(user + "_auth", "GET", "/metrics", user=user)
        upload("private_a")
        upload("private_b")
        if "C" in keys:
            upload("private_c")
            ask("C", "private_c", "C_private", pressure=99)
        ask("A", "private_a", "A_private", pressure=42)
        ask("B", "private_b", "B_private", pressure=65)
        ask("B", "private_a", "B_cannot_read_private_A")
        ask("A", "private_b", "A_cannot_read_private_B")
        a_keys, b_keys = cached_keys("A", "private_a"), cached_keys("B", "private_b")
        c_keys = cached_keys("C", "private_c") if "C" in keys else []
        delete("private_a")
        check("private_A_payload_physically_deleted", gone(a_keys))
        check("private_B_payload_unchanged", remain(b_keys))
        if "C" in keys:
            check("other_tenant_cache_after_private_delete", remain(c_keys))
        ask("A", "private_a", "A_private_deleted")
        ask("B", "private_b", "B_private_unchanged", pressure=65, cached=True)

        upload("public_a")
        check("public_upload_invalidates_tenant_cache", gone(b_keys))
        ask("A", "public_a", "A_public", pressure=88)
        ask("B", "public_a", "B_public", pressure=88)
        shared_a_keys, shared_b_keys = cached_keys("A", "public_a"), cached_keys("B", "public_a")
        check("public_answer_cache_keys_are_user_scoped", not set(shared_a_keys) & set(shared_b_keys))
        ask("A", "public_a", "A_public_cached", pressure=88, cached=True)
        ask("B", "public_a", "B_public_cached", pressure=88, cached=True)
        if "C" in keys:
            ask("C", "public_a", "C_cross_tenant_denied")
            check("other_tenant_cache_after_public_upload", remain(c_keys))
        request("B_cannot_delete_public", "DELETE", "/documents/" + documents["public_a"]["document_id"], user="B", expected=403)
        check("unauthorized_delete_keeps_public_payloads", remain(shared_a_keys + shared_b_keys))
        ask("B", "public_a", "B_public_after_denied_delete", pressure=88, cached=True)
        ask("A", "public_a", "A_public_fresh_after_denied_delete", pressure=88, use_cache=False)

        delete("public_a")
        check("public_payloads_physically_deleted_for_both_users", gone(shared_a_keys + shared_b_keys))
        ask("A", "public_a", "A_public_deleted")
        ask("B", "public_a", "B_public_deleted")
        ask("B", "private_b", "B_private_document_survived", pressure=65)
        if "C" in keys:
            check("other_tenant_cache_after_public_delete", remain(c_keys))
            ask("C", "private_c", "C_private_unchanged", pressure=99, cached=True)
        completed = True
    except (httpx.HTTPError, RedisError, ValueError, KeyError, TypeError, KeyboardInterrupt) as exc:
        report["errors"].append({"type": type(exc).__name__, "message": str(exc)})
        print(f"ERROR {type(exc).__name__}: {exc}", flush=True)
    finally:
        for name in documents:
            if report["cleanup"][name]["status"] != "deleted":
                try:
                    delete(name)
                except Exception as exc:
                    report["cleanup"][name]["status"] = "failed"
                    report["errors"].append({"type": type(exc).__name__, "message": str(exc)})
        for row in report["cleanup"].values():
            if row["status"] == "upload_started":
                row["status"] = "unknown_document_id"
        report["cross_tenant_tested"] = "C" in keys
        report["usage_totals"] = {}
        for field in ("llm_calls", "input_tokens", "output_tokens"):
            values = [row[field] for row in report["queries"].values()]
            report["usage_totals"][field] = sum(values) if all(value is not None for value in values) else None
        report["decision"] = "PASS" if completed and all(report["checks"].values()) and not report["errors"] and all(
            row["status"] == "deleted" for row in report["cleanup"].values()) else "FAIL"
        save()
        print(f"\nDocument visibility: {report['decision']} ({sum(report['checks'].values())}/{len(report['checks'])} executed checks)")
        print("Cross-tenant live test:", "executed" if "C" in keys else "not requested")
        print("Usage:", report["usage_totals"])
        print("Report:", path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--cross-tenant", action="store_true", help="Also test a third user from a different tenant")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--env-file", type=Path, default=RUNTIME_ENV_FILE, help="Same configuration used by the API")
    args = parser.parse_args()
    try:
        settings = load_runtime_settings(args.env_file)
    except ValueError as exc:
        parser.error(str(exc))
    variables = {"A": "RAG_TEST_API_KEY", "B": "RAG_TEST_OTHER_KEY"}
    if args.cross_tenant:
        variables["C"] = "RAG_TEST_CROSS_TENANT_KEY"
    local_keys = dotenv_values(ROOT / ".env.local", interpolate=False)
    keys = {}
    for user, variable in variables.items():
        value = os.environ.get(variable) or local_keys.get(variable)
        if value:
            print(f"User {user}: using configured test API key.", flush=True)
        else:
            value = getpass.getpass(f"User {user} API Key: ")
        keys[user] = value.strip()
    registry = ApiKeyRegistry(settings.auth_api_keys)
    try:
        principals = {user: registry.authenticate(key) for user, key in keys.items()}
    except PermissionError:
        parser.error("Enter registered user API keys")
    if principals["A"].scope == principals["B"].scope or principals["A"].tenant_id != principals["B"].tenant_id:
        parser.error("A and B must be different users in the same tenant")
    if args.cross_tenant and principals["C"].tenant_id == principals["A"].tenant_id:
        parser.error("C must belong to a different tenant")
    prefix = "VIS-" + uuid.uuid4().hex[:12].upper()
    directory = OUTPUT / (datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + prefix)
    print("This test ingests real files and calls the configured LLM. It cleans up its own files through the API.", flush=True)
    with httpx.Client(base_url=args.api_url.rstrip("/"), timeout=httpx.Timeout(args.timeout, connect=10), trust_env=False) as api:
        with Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=settings.redis_timeout_seconds) as redis:
            report = run_test(api, redis, keys, principals, directory, prefix)
    return 0 if report["decision"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
