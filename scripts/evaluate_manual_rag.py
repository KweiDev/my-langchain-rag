"""Test PDF ingestion, cross-page citations, and cache hits against the RAG API."""

import argparse
import hashlib
import json
import re
import secrets
import sys
import unicodedata
from getpass import getpass
from pathlib import Path
from uuid import uuid4

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import RUNTIME_ENV_FILE, load_runtime_settings
from src.generation.evidence import claim_citations

SAMPLE_QUERY = ROOT / "evaluation/fixtures/manual/sample_query.json"
FX3U_CASE = {
    "sha256": "c2b10f705a09710a0d0c8e3c12a7ef02d2c2c9040cc8ab197c72f8d025f5d0b3",
    "document_number": "JY997D17801H",
    "document_title": "三菱 FX3U 硬件手册",
    "document_version": "H",
    "question": "FX2N-8EYT-H 的电感性负载表列规格是多少？"
                "按该行的 *5 脚注，同一公共端的四个输出点合计负载上限是多少？请分别回答并引用依据。",
    "expected": {"voltage_dc": 24, "table_watts": 24, "table_page": 7,
                 "footnote_watts": 48, "footnote_page": 8},
}
OUTPUT = ROOT / "evaluation/cache/chinese_industrial/reports/live_manual"


def test_key_path(port):
    return OUTPUT / f".test-api-key-{port}"


def serve(port, env_file=RUNTIME_ENV_FILE):
    import uvicorn

    from src.main import create_app

    key = "rag_" + secrets.token_urlsafe(32)
    instance = uuid4().hex[:12]
    directory = OUTPUT / ("server-" + instance)
    settings = load_runtime_settings(env_file, chroma_host=None, chroma_persist_dir=str(directory / "chroma"), auth_api_keys={
        hashlib.sha256(key.encode()).hexdigest(): {"tenant_id": "manual-test-" + instance, "user_id": "tester"},
    })

    config = uvicorn.Config(create_app(settings), host="127.0.0.1", port=port)
    with config.bind_socket() as listener:
        path = test_key_path(port)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(key, encoding="utf-8")
        print(f"Isolated Chroma: {directory / 'chroma'}", flush=True)
        print("Temporary test key saved for the local test client.", flush=True)
        uvicorn.Server(config).run(sockets=[listener])


def has_watts(value, watts):
    return bool(re.search(rf"(?<![\d.]){watts}(?:\.0+)?\s*(?:w(?![a-z])|瓦)",
                          unicodedata.normalize("NFKC", value).lower()))


def answer_checks(result, upload, expected):
    chunks = set(upload["chunk_ids"])
    sources = {source["id"]: source for source in result["sources"]}
    citations = [cite for claim in result["claims"] for cite in claim_citations(claim)]
    trace = result["correction_trace"] or {}
    scope = trace.get("source_constraint") or {}

    def literal(cite):
        source = sources.get(cite["source_id"])
        start, end, quote = cite.get("start_char"), cite.get("end_char"), cite.get("quote")
        return (source is not None and type(start) is int and type(end) is int
                and 0 <= start < end <= len(source["text"]) and source["text"][start:end] == quote
                and bool(cite.get("source_locations")))

    def cited_value(watts, page):
        return any(literal(cite) and has_watts(cite["quote"], watts)
                   and any(location["page"] == page for location in cite["source_locations"]) for cite in citations)

    voltage = expected["voltage_dc"]
    dc_voltage = rf"(?:dc\s*{voltage}\s*v|{voltage}\s*v\s*dc|直流\s*{voltage}\s*(?:v|伏)|{voltage}\s*(?:v|伏)\s*直流)"
    return {
        "cold_llm_answer": not result["cached"] and not result["abstained"] and trace.get("llm_calls", 0) > 0,
        "expected_values": has_watts(result["answer"], expected["table_watts"])
        and has_watts(result["answer"], expected["footnote_watts"]),
        "expected_voltage": bool(re.search(dc_voltage, unicodedata.normalize("NFKC", result["answer"]).lower())),
        "scope_matches_upload": scope.get("status") == "matched" and scope.get("document_ids") == [upload["document_id"]],
        "candidates_from_uploaded_pdf": bool(result["candidate_ids"]) and set(result["candidate_ids"]) <= chunks,
        "retrieved_from_uploaded_pdf": bool(result["retrieved_ids"]) and set(result["retrieved_ids"]) <= chunks,
        "sources_from_uploaded_pdf": bool(sources) and set(sources) <= chunks and all(
            s["metadata"].get("document_id") == upload["document_id"] for s in sources.values()),
        "literal_citation_offsets": bool(citations) and all(literal(cite) for cite in citations),
        f"cites_table_page_{expected['table_page']}": cited_value(expected["table_watts"], expected["table_page"]),
        f"cites_footnote_page_{expected['footnote_page']}": cited_value(expected["footnote_watts"], expected["footnote_page"]),
    }


def run_test(client, *, manual=None, directory=None):
    case = (json.loads(SAMPLE_QUERY.read_text(encoding="utf-8")) if manual is None else FX3U_CASE)
    manual = SAMPLE_QUERY.with_name(case["file"]) if manual is None else manual
    if not manual.is_file() or hashlib.sha256(manual.read_bytes()).hexdigest() != case["sha256"]:
        raise ValueError(f"Expected the original PDF for {case['document_number']} at {manual}.")
    number = case["document_number"] + "-SMOKE-" + uuid4().hex[:12].upper()
    directory = directory if directory is not None else OUTPUT / number
    directory.mkdir(parents=True)
    path = directory / "report.json"
    query = {"query": f"仅依据文件编号为 {number} 的资料，{case['question']}",
             "top_k": 5, "use_cache": True}
    report = {"decision": "INCOMPLETE", "query": query, "pdf_sha256": case["sha256"],
              "expected": case["expected"],
              "responses": {}, "checks": {}}

    def save():
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def request(label, method, endpoint, **kwargs):
        print(f"[{label}] {method} {endpoint}", flush=True)
        response = client.request(method, endpoint, **kwargs)
        body = response.json()
        report["responses"][label] = {"http_status": response.status_code, "body": body}
        save()
        response.raise_for_status()
        return body

    try:
        ready = request("ready", "GET", "/ready")
        if ready.get("status") != "ready" or ready.get("cache_ready") is not True:
            raise ValueError("The test API and its configured Redis must be ready.")
        with manual.open("rb") as pdf:
            upload = request("upload", "POST", "/ingest/file", headers={"Idempotency-Key": number},
                             files={"file": (manual.name, pdf, "application/pdf")},
                             data={"document_number": number, "document_title": case["document_title"],
                                   "document_version": case["document_version"], "visibility": "private"})
        if upload.get("status") != "success" or not upload.get("document_id") or not upload.get("chunk_ids"):
            raise ValueError("PDF upload returned no indexed chunks.")
        print(f"Indexed {len(upload['chunk_ids'])} PDF chunks", flush=True)
        cold = request("cold", "POST", "/query", json=query)
        warm = request("warm", "POST", "/query", json=query)
        report["checks"] = answer_checks(cold, upload, case["expected"])
        report["checks"]["warm_redis_hit"] = warm["cached"] and not warm["stage_latency_ms"]
        report["checks"]["warm_same_answer_and_citations"] = all(warm[k] == cold[k] for k in ("answer", "claims", "sources"))
        report["decision"] = "PASS" if all(report["checks"].values()) else "FAIL"
        print(cold["answer"])
        for item, passed in report["checks"].items():
            print(f"{'PASS' if passed else 'FAIL'} {item}")
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        report["error"] = {"type": type(exc).__name__, "detail": str(exc)}
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
    finally:
        save()
        print(f"{report['decision']} | Report: {path}", flush=True)
    return report


def evaluate(port, manual=None):
    key_file = test_key_path(port)
    key = (key_file.read_text(encoding="utf-8") if key_file.is_file()
           else getpass("Paste the temporary X-API-Key from the test server: ")).strip()
    if not key:
        raise SystemExit("A temporary X-API-Key is required.")
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"X-API-Key": key},
                      timeout=httpx.Timeout(600.0, connect=5.0), trust_env=False) as client:
        try:
            report = run_test(client, manual=manual)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    return 0 if report["decision"] == "PASS" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("serve", "run"), nargs="?", default="run")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--manual", type=Path, help="Use the original 8-page FX3U PDF instead of the bundled sample")
    parser.add_argument("--env-file", type=Path, default=RUNTIME_ENV_FILE, help="Configuration for the test server")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    if args.stage == "serve":
        try:
            serve(args.port, args.env_file)
        except ValueError as exc:
            parser.error(str(exc))
        return 0
    return evaluate(args.port, args.manual)


if __name__ == "__main__":
    sys.exit(main())
