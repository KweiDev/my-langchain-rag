from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.agents.corrective import CorrectiveRAG, fill_query
from src.agents.orchestrator import RAGOrchestrator
from src.cache.redis_cache import RedisCache
from src.evaluation.metrics import EvaluationMetrics
from src.generation.generator import GroundedGenerator
from src.ingestion.document_processor import BGEChunkProcessor
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.vector_store import VectorStoreManager
from tests.conftest import HashEmbeddings


def doc(cid, text, principal, index=0):
    return {"id": cid, "text": text, "score": 0.9, "metadata": {
        "tenant_id": principal.tenant_id, "user_id": principal.user_id,
        "document_id": "manual", "chunk_index": index, "total_chunks": 100,
    }}


def assessment(status, *, claims=(), evidence=(), neighbors=(), rewrite=""):
    return ({"status": status, "claims": list(claims), "evidence": list(evidence),
             "neighbors": list(neighbors), "missing_information": "", "rewrite_query": rewrite},
            {"input_tokens": 100, "output_tokens": 20})


def claim(cid, text):
    return {"source_id": cid, "quote": text, "text": text}


async def test_first_batch_stops_and_never_reretrieves(settings, alice):
    docs = [doc(str(i), f"fact {i}", alice, i) for i in range(20)]
    retriever = SimpleNamespace(search=AsyncMock(return_value=(docs, [d["id"] for d in docs])),
                                neighbor=AsyncMock())
    generator = SimpleNamespace(assess=AsyncMock(return_value=assessment("sufficient", claims=[claim("0", "fact 0")])))
    result, read, _, _ = await CorrectiveRAG(retriever, generator, settings).run("question", principal=alice)
    assert not result["abstained"]
    assert len(read) == 5
    assert result["correction_trace"]["llm_calls"] == 1
    retriever.search.assert_awaited_once()
    retriever.neighbor.assert_not_called()


async def test_format_retry_counts_as_api_call_not_read_round(settings, alice):
    docs = [doc(str(i), f"fact {i}", alice, i) for i in range(20)]
    retriever = SimpleNamespace(search=AsyncMock(return_value=(docs, [d["id"] for d in docs])),
                                neighbor=AsyncMock())
    payload, usage = assessment("sufficient", claims=[claim("0", "fact 0")])
    usage.update(input_tokens=200, output_tokens=40, format_retries=1, format_errors=[{"error": "invalid JSON"}])
    generator = SimpleNamespace(assess=AsyncMock(return_value=(payload, usage)))
    result, read, _, _ = await CorrectiveRAG(retriever, generator, settings).run("question", principal=alice)
    trace = result["correction_trace"]
    assert trace["llm_calls"] == 2 and trace["read_rounds"] == 1 and trace["format_retries"] == 1
    assert len(read) == 5 and trace["input_tokens"] == 200 and trace["output_tokens"] == 40
    assert trace["rounds"][0]["format_errors"] == [{"error": "invalid JSON"}]


async def test_neighbor_shares_next_batch_and_prior_quote_is_retained(settings, alice):
    docs = [doc(str(i), "Useful first fact.\n### Conditions" if i == 0 else f"filler {i}", alice, i)
            for i in range(20)]
    adjacent = doc("adjacent", "Exception is 42.", alice, 21)
    retriever = SimpleNamespace(search=AsyncMock(return_value=(docs, [d["id"] for d in docs])),
                                neighbor=AsyncMock(return_value=adjacent))
    generator = SimpleNamespace(assess=AsyncMock(side_effect=[
        assessment("partial", evidence=[{"source_id": "0", "quote": "Useful first fact."}],
                   neighbors=[{"source_id": "0", "direction": "next", "boundary_quote": "### Conditions"}]),
        assessment("sufficient", claims=[claim("0", "Useful first fact."), claim("adjacent", "Exception is 42.")]),
    ]))
    result, read, _, _ = await CorrectiveRAG(retriever, generator, settings).run("question", principal=alice)
    trace = result["correction_trace"]
    assert not result["abstained"]
    assert trace["rounds"][1]["batch_ids"] == ["adjacent", "5", "6", "7", "8"]
    assert len(read) == 10 and trace["input_tokens"] == 200
    assert generator.assess.await_args_list[1].args[2] == [{"source_id": "0", "quote": "Useful first fact."}]
    assert retriever.search.await_count == 1


async def test_rewrite_excludes_seen_and_preserves_original_question(settings, alice):
    settings.corrective_initial_depth = 5
    initial = [doc(str(i), f"filler {i}", alice, i) for i in range(5)]
    corrected = doc("new", "answer 123", alice)
    retriever = SimpleNamespace(search=AsyncMock(side_effect=[(initial, [d["id"] for d in initial]),
                                                               ([corrected], ["new"])]), neighbor=AsyncMock())
    generator = SimpleNamespace(assess=AsyncMock(side_effect=[
        assessment("insufficient", rewrite="more specific terms"),
        assessment("sufficient", claims=[claim("new", "answer 123")]),
    ]))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("original", principal=alice)
    assert not result["abstained"]
    assert retriever.search.await_args.args == ("more specific terms", 50)
    assert set(retriever.search.await_args.kwargs["exclude"]) >= {str(i) for i in range(5)}
    assert all(call.args[0] == "original" for call in generator.assess.await_args_list)
    assert result["correction_trace"]["corrections"] == 1


async def test_invalid_claims_and_neighbor_hint_do_not_succeed(settings, alice):
    settings.corrective_max_rounds = 1
    docs = [doc("a", "true content", alice)]
    retriever = SimpleNamespace(search=AsyncMock(return_value=(docs, ["a"])), neighbor=AsyncMock())
    generator = SimpleNamespace(assess=AsyncMock(return_value=assessment(
        "sufficient", claims=[claim("a", "invented")],
        neighbors=[{"source_id": "other", "direction": "next", "boundary_quote": "invented"}]
    )))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("question", principal=alice)
    assert result["abstained"] and result["_cacheable"] is False
    assert result["correction_trace"]["rounds"][0]["status"] == "invalid_claims"
    retriever.neighbor.assert_not_called()


async def test_hybrid_and_adjacent_are_scoped_and_epoch_sensitive(settings, alice, bob):
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    retriever = HybridRetriever(store, settings)
    try:
        record = await store.add_documents([
            {"text": "alpha ZX-123 overview", "metadata": {"kind": "manual"}},
            {"text": "alpha ZX-123 exception", "metadata": {"kind": "manual"}},
        ], principal=alice)
        await store.add_documents([{"text": "alpha ZX-123 secret"}], principal=bob)
        results, ids = await retriever.search("ZX-123", 20, principal=alice, epoch="v1")
        assert set(ids) == set(record["chunk_ids"])
        anchor = next(d for d in results if d["metadata"]["chunk_index"] == 0)
        next_doc = await retriever.neighbor(anchor, 1, principal=alice)
        assert next_doc["id"] == record["chunk_ids"][1]
        assert await retriever.neighbor(anchor, 1, principal=alice, filters={"kind": {"$eq": "other"}}) is None
        with pytest.raises(PermissionError):
            await retriever.neighbor(anchor, 1, principal=bob)
        await store.delete_document(record["document_id"], principal=alice)
        assert await retriever.search("ZX-123", 20, principal=alice, epoch="v2") == ([], [])
    finally:
        await store.close()


async def test_corrective_langgraph_route(settings, alice):
    settings.rag_mode = "corrective"
    settings.generation_backend = "openai"
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    generator = GroundedGenerator()
    try:
        record = await store.add_documents([{"text": "TTL is 60 seconds."}], principal=alice)
        cid = record["chunk_ids"][0]
        generator.assess = AsyncMock(return_value=assessment("sufficient", claims=[claim(cid, "TTL is 60 seconds.")]))
        orchestrator = RAGOrchestrator(store, RedisCache(enabled=False), EvaluationMetrics(), generator, settings)
        result = await orchestrator.process_query("TTL?", use_cache=False, principal=alice)
        assert result["correction_trace"]["llm_calls"] == 1
        assert result["sources"][0]["id"] == cid
    finally:
        await store.close()


async def test_assessment_uses_structured_output_and_reports_token_usage():
    import json

    payload, _ = assessment("partial")
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
                               usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4))
    create = AsyncMock(return_value=response)
    generator = GroundedGenerator(client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    actual, usage = await generator.assess("question", [], [], allow_neighbors=True, allow_rewrite=False)
    assert actual == payload and usage == {"input_tokens": 12, "output_tokens": 4}
    assert create.await_args.kwargs["response_format"]["json_schema"]["name"] == "corrective_answer"


def test_rewrite_retains_standard_and_model_identifiers():
    original = "GB/T 34015.4—2021 和 S7-1200 的要求是什么？"
    assert fill_query(original, "标示位置和设备要求") == "标示位置和设备要求 GB/T 34015.4—2021 S7-1200"
    assert fill_query(original, "GB/T 34015.4—2021 S7-1200 标志要求") == "GB/T 34015.4—2021 S7-1200 标志要求"


def test_token_chunking_preserves_source_offsets_and_overlap():
    def tokenizer(text, add_special_tokens=False, **kwargs):
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))],
                "input_ids": list(range(len(text) + 2 * add_special_tokens))}

    text = "ABCDEFGHIJKLMN" * 20
    chunks = BGEChunkProcessor(64, 8, tokenizer).process_text(text)
    assert len(chunks) > 1
    assert all(chunk["text"] in text and len(chunk["text"]) <= 64 for chunk in chunks)
    assert all(chunks[i]["text"][-8:] == chunks[i + 1]["text"][:8] for i in range(len(chunks) - 1))
    assert [chunk["metadata"]["chunk_index"] for chunk in chunks] == list(range(len(chunks)))


def test_corrective_api_response_and_private_scope(settings):
    from fastapi.testclient import TestClient

    from src.main import create_app

    settings.rag_mode = "corrective"
    settings.generation_backend = "openai"
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    generator = GroundedGenerator()

    async def answer(query, documents, evidence, **kwargs):
        first = documents[0]
        return assessment("sufficient", claims=[claim(first["id"], first["text"])])

    generator.assess = AsyncMock(side_effect=answer)
    with TestClient(create_app(settings, vector_store=store, generator=generator)) as client:
        alice = {"X-API-Key": "alice-key"}
        bob = {"X-API-Key": "bob-key"}
        record = client.post("/ingest", headers=alice, json={"text": "Alice confidential TTL is 60 seconds."})
        assert record.status_code == 200
        response = client.post("/query", headers=alice, json={"query": "TTL"})
        assert response.status_code == 200
        assert response.json()["correction_trace"]["llm_calls"] == 1
        assert response.json()["sources"][0]["id"] == record.json()["chunk_ids"][0]
        response = client.post("/query", headers=bob, json={"query": "TTL"})
        assert response.status_code == 200 and response.json()["abstained"]
        assert response.json()["sources"] == []
        assert generator.assess.await_count == 1
