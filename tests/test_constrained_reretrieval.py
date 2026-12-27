from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.agents.corrective import CorrectiveRAG
from src.retrieval.corrective_expansion import plan_expansion
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.vector_store import VectorStoreManager
from tests.conftest import HashEmbeddings
from tests.test_corrective import doc
from tests.test_evidence import span_assessment


def configure(settings):
    settings.corrective_evidence_mode = "span"
    settings.corrective_evidence_memory = True
    settings.corrective_memory_preserve_order = True
    settings.corrective_constrained_reretrieve = True
    settings.corrective_max_rewrites = 1
    settings.corrective_reretrieve_max_chunks = 10
    settings.corrective_initial_depth = 20
    settings.corrective_max_rounds = 8


def response(status, missing="", claims=(), retained=()):
    raw, usage = span_assessment(status, claims=list(claims), retained=list(retained))
    raw["missing_information"] = missing
    return raw, usage


async def test_expansion_is_exhaustion_only_and_caps_added_chunks(settings, alice):
    configure(settings)
    initial = [doc(str(i), "Pump cooling system requires differential pressure monitoring.", alice, i) for i in range(20)]
    added = [doc(f"new{i}", "Pump pressure value 42." if i == 9 else "Other text", alice, 20 + i) for i in range(30)]
    question = "What is the pump pressure?"
    search = AsyncMock(side_effect=[(initial, [d["id"] for d in initial]), (added, [d["id"] for d in added])])
    retriever = SimpleNamespace(search=search, neighbor=AsyncMock())

    async def assess(query, documents, evidence, **options):
        if any("value 42" in s["text"] for d in documents for s in d["spans"]):
            supporting = next(s["id"] for d in documents for s in d["spans"] if "value 42" in s["text"])
            return response("sufficient", claims=[{"text": "Pump pressure value 42.", "evidence_ids": [supporting]}])
        return response("partial", "Missing pump differential pressure value", retained=[documents[0]["spans"][0]["id"]])

    generator = SimpleNamespace(assess_spans=AsyncMock(side_effect=assess))
    result, read, _, _ = await CorrectiveRAG(retriever, generator, settings).run(question, principal=alice)
    trace = result["correction_trace"]
    assert not result["abstained"] and search.await_count == 2
    assert search.await_args.args[0].startswith(question)
    assert search.await_args.args[1] == 50
    assert search.await_args.kwargs["exclude"] == frozenset(str(i) for i in range(20))
    assert trace["corrections"] == 1 and len(read) == 30
    assert trace["constrained_reretrieval"]["read_after"] == 10
    assert trace["constrained_reretrieval"]["rounds_after"] == 2
    assert all(call.args[0] == question and not call.kwargs["allow_rewrite"] for call in generator.assess_spans.await_args_list)
    assert all(not call.kwargs["allow_neighbors"] for call in generator.assess_spans.await_args_list[4:])


@pytest.mark.parametrize("status,missing,reason", [("conflict", "pump pressure", "assessment_not_missing_evidence"),
    ("partial", "No relevant information", "no_specific_question_gap")])
async def test_no_expansion_for_conflict_or_generic_gap(settings, alice, status, missing, reason):
    configure(settings)
    initial = [doc("one", "Other fact", alice)]
    retriever = SimpleNamespace(search=AsyncMock(return_value=(initial, ["one"])), neighbor=AsyncMock())
    generator = SimpleNamespace(assess_spans=AsyncMock(return_value=response(status, missing)))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("pump pressure", principal=alice)
    assert result["abstained"] and retriever.search.await_count == 1
    assert result["correction_trace"]["constrained_reretrieval"]["reason"] == reason


async def test_sufficient_and_fully_read_scope_skip_expansion(settings, alice):
    configure(settings)
    settings.corrective_source_constraint = True
    initial = [doc("one", "Pump pressure 42", alice)]
    initial[0]["metadata"].update(source="pump.pdf", document_title="pump.pdf", total_chunks=1)
    retriever = SimpleNamespace(search=AsyncMock(return_value=(initial, ["one"])), neighbor=AsyncMock(),
                                find_source_documents=AsyncMock(return_value=["manual"]))
    q = "仅依据《pump.pdf》给出 pump pressure"
    generator = SimpleNamespace(assess_spans=AsyncMock(return_value=response("partial", "pump pressure")))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run(q, principal=alice)
    assert result["correction_trace"]["constrained_reretrieval"]["reason"] == "all_scoped_chunks_read"
    retriever.search.assert_awaited_once()
    retriever.search.reset_mock()
    generator.assess_spans.return_value = response("sufficient", claims=[{"text": "Pump pressure 42", "evidence_ids": ["E1"]}])
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run(q, principal=alice)
    assert not result["abstained"]
    retriever.search.assert_awaited_once()


def test_query_preserves_original_and_only_adds_grounded_terms():
    question = "GB/T 34015.4—2021 S7-1200 温度检测的要求是什么？"
    missing = "仍缺少温度检测的非制冷红外探测器校准说明，假设温度上限 999℃"
    plan = plan_expansion(question, "partial", missing, [{"quote": "非制冷红外探测器校准说明"}], {}, (), "grounded")
    assert plan["status"] == "planned" and plan["query"].startswith(question)
    assert plan["terms"] and all(term in "非制冷红外探测器校准说明" for term in plan["terms"])
    assert "999" not in plan["query"]


async def test_expansion_keeps_original_scope_and_rejects_other_document(settings, alice):
    configure(settings)
    settings.corrective_source_constraint = True
    initial = doc("one", "Pump pressure is measured", alice)
    initial["metadata"].update(source="pump.pdf", document_title="pump.pdf")
    forbidden = doc("two", "Pump pressure value 42", alice, 21)
    forbidden["metadata"]["document_id"] = "different_document"
    search = AsyncMock(side_effect=[([initial], ["one"]), ([forbidden], ["two"])])
    retriever = SimpleNamespace(search=search, neighbor=AsyncMock(), find_source_documents=AsyncMock(return_value=["manual"]))
    generator = SimpleNamespace(assess_spans=AsyncMock(return_value=response("partial", "pump pressure value")))
    with pytest.raises(PermissionError, match="Out-of-scope"):
        await CorrectiveRAG(retriever, generator, settings).run("仅依据《pump.pdf》回答 pump pressure", principal=alice)
    assert search.await_args_list[0].kwargs["filters"] == search.await_args_list[1].kwargs["filters"]
    assert generator.assess_spans.await_count == 1


async def test_request_local_reuse_keeps_scope_and_avoids_second_vector_and_sparse_build(settings, alice, bob):
    settings.bm25_cached_scopes = 1
    settings.bm25_preserve_global_index = True
    embeddings = HashEmbeddings()
    store = VectorStoreManager(settings, embeddings=embeddings)
    retriever = HybridRetriever(store, settings)
    try:
        source = await store.add_documents([{"text": "pump pressure 42"}, {"text": "pump pressure 44"}], principal=alice)
        await store.add_document("private pump pressure 999", principal=bob)
        await retriever.search("pump pressure", 20, principal=alice, epoch="epoch-1")
        filters = {"document_id": {"$eq": source["document_id"]}}
        context = retriever.create_request_context(principal=alice, filters=filters, epoch="epoch-1")
        before_embeddings, before_builds = embeddings.calls, retriever.sparse_cache_builds
        first, _ = await retriever.search("pump pressure", 1, principal=alice, filters=filters, epoch="epoch-1", request_context=context)
        second, _ = await retriever.search("pump pressure", 50, principal=alice, filters=filters, epoch="epoch-1",
                                           exclude=[first[0]["id"]], request_context=context)
        assert len(second) == 1 and all(alice.owns(doc["metadata"]) for doc in second)
        assert embeddings.calls == before_embeddings + 1
        assert retriever.sparse_cache_builds == before_builds + 1
        assert context.diagnostics()["embedding_reuses"] == context.diagnostics()["sparse_reuses"] == 1
        fresh, _ = await retriever.search("pump pressure", 50, principal=alice, filters=filters, epoch="epoch-1", exclude=[first[0]["id"]])
        assert second == fresh
        for principal, scope, epoch in ((bob, filters, "epoch-1"), (alice, None, "epoch-1"), (alice, filters, "epoch-2")):
            with pytest.raises(PermissionError):
                await retriever.search("pump pressure", 20, principal=principal, filters=scope, epoch=epoch, request_context=context)
        new_context = retriever.create_request_context(principal=alice, filters=filters, epoch="epoch-1")
        await retriever.search("pump pressure", 20, principal=alice, filters=filters, epoch="epoch-1", request_context=new_context)
        assert new_context.diagnostics()["embedding_reuses"] == 0 and new_context.diagnostics()["sparse_reuses"] == 0
    finally:
        await store.close()
