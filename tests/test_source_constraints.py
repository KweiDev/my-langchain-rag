from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.agents.corrective import CorrectiveRAG
from src.generation.generator import GroundedGenerator
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.source_constraints import SourceReference, parse_source_references, resolve_source_scope
from src.retrieval.vector_store import VectorStoreManager
from tests.conftest import HashEmbeddings
from tests.test_corrective import doc
from tests.test_evidence import span_assessment


@pytest.mark.parametrize("question,expected", [
    ("仅依据文件编号为 RAGTEST-ABSENT-E8EFD85D877D 的细则回答问题。", (SourceReference("document_number", "RAGTEST-ABSENT-E8EFD85D877D"),)),
    ("根据《工业手册》，最大电流是多少？", (SourceReference("document_title", "工业手册"),)),
    ("请只从《工业手册》中查找最大电流。", (SourceReference("document_title", "工业手册"),)),
    ("请基于《工业手册》回答最大电流。", (SourceReference("document_title", "工业手册"),)),
    ("仅从《工业手册》查找，依据GB/T 34015.4-2021所列条件。", (SourceReference("document_title", "工业手册"),)),
    ("依据 s71200_system_manual_zh.pdf 回答。", (SourceReference("source", "s71200_system_manual_zh.pdf"),)),
    ("根据文件编号 DOC-123（版本为 V2）回答。", (SourceReference("document_number", "DOC-123", "V2"),)),
    ("对比《设备A》和《设备B》的电流。", (SourceReference("document_title", "设备A"), SourceReference("document_title", "设备B"))),
    ("依据标准 GB/T 34015.4—2021 回答。", (SourceReference("document_number", "GB/T 34015.4—2021"),)),
    ("仅依据文件编号 DOC-123 回答。根据GB/T 24249—2009标准，电阻率是多少？", (SourceReference("document_number", "DOC-123"),)),
    ("仅依据文件编号 ＡＢＣ－１２３ 回答。", (SourceReference("document_number", "ABC-123"),)),
    ("FX3U继电器的最大负载电流是多少？", ()),
    ("GB/T 34015.4—2021 中有哪些术语？", ()),
    ("请说明MS-9180B的电源规格。", ()),
])
def test_parse_explicit_document_metadata(question, expected):
    assert parse_source_references(question) == expected


def test_document_scope_filter_only_derives_required_equalities():
    assert parse_source_references("设备参数", {"$and": [{"document_id": {"$eq": "abc"}}, {"kind": {"$eq": "manual"}}]}) == (SourceReference("document_id", "abc"),)
    assert not parse_source_references("设备参数", {"$or": [{"document_id": {"$eq": "abc"}}, {"kind": {"$eq": "manual"}}]})


async def test_real_chroma_source_lookup_version_acl_and_legacy(settings, alice, bob, other_tenant):
    embeddings = HashEmbeddings()
    store = VectorStoreManager(settings, embeddings=embeddings)
    retriever = HybridRetriever(store, settings)
    try:
        one = await store.add_documents([{"text": "供电为42 V", "metadata": {"source": "设备手册.pdf", "document_number": "DOC-123", "document_version": "V1"}},
                                         {"text": "另一个章节"}], principal=alice)
        two = await store.add_document("供电为50 V", {"document_number": "DOC-123", "document_version": "V2"}, principal=alice)
        await store.add_document("Bob private", {"document_number": "DOC-123", "document_version": "V2"}, principal=bob)
        await store.add_document("Other private", {"document_number": "OTHER-ONLY"}, principal=other_tenant)
        calls_before = embeddings.calls
        ambiguous = await resolve_source_scope("依据文件编号 DOC-123 回答。", retriever, principal=alice)
        assert ambiguous.status == "ambiguous"
        matched = await resolve_source_scope("依据文件编号 DOC-123（版本为 V2）回答。", retriever, principal=alice)
        assert matched.document_ids == (two,)
        title = await resolve_source_scope("根据《设备手册》回答。", retriever, principal=alice)
        assert title.document_ids == (one["document_id"],)
        absent = await resolve_source_scope("依据文件编号 OTHER-ONLY 回答。", retriever, principal=alice)
        assert absent.status == "not_found_or_inaccessible" and embeddings.calls == calls_before
        # Every chunk inherits the document-level identity.
        stored = await store.get_documents(principal=alice, filters={"document_id": one["document_id"]})
        assert all(d["metadata"]["document_number_key"] == "doc-123" for d in stored)
        docs, _ = await retriever.search("供电电压", 20, principal=alice, filters=matched.filters)
        assert docs and all(d["metadata"]["document_id"] == two for d in docs)
        assert await retriever.neighbor(docs[0], 1, principal=alice, filters=matched.filters) is None
        await store.delete_document(two, principal=alice)
        assert (await resolve_source_scope("依据文件编号 DOC-123（版本为 V2）回答。", retriever, principal=alice)).status == "not_found_or_inaccessible"
        before = embeddings.calls
        assert await store.update_document_identity(one["document_id"], {"document_number": "DOC-456"}, principal=bob) == 0
        assert await store.update_document_identity(one["document_id"], {"document_number": "DOC-456"}, principal=alice) == 2
        assert embeddings.calls == before
        assert (await resolve_source_scope("依据文件编号 DOC-456 回答。", retriever, principal=alice)).document_ids == (one["document_id"],)
        assert (await resolve_source_scope("依据文件编号 DOC-123 回答。", retriever, principal=alice)).status == "not_found_or_inaccessible"
        # Old chunks with only filename metadata still support exact legacy lookup.
        client = await store._get_client()
        client.add(ids=["legacy"], embeddings=[[1.0] + [0.0] * 63], documents=["legacy"], metadatas=[{
            "tenant_id": alice.tenant_id, "user_id": alice.user_id, "document_id": "legacy-doc", "source": "old.pdf"}])
        assert (await resolve_source_scope("依据《old》回答。", retriever, principal=alice)).document_ids == ("legacy-doc",)
    finally:
        await store.close()


async def test_source_catalog_cache_is_scope_and_epoch_bound(settings, alice, bob):
    embeddings = HashEmbeddings()
    store = VectorStoreManager(settings, embeddings=embeddings)
    retriever = HybridRetriever(store, settings)
    try:
        a = await store.add_document("alice fact", {"document_number": "ABC", "document_version": "V1", "source": "Handbook.pdf"}, principal=alice)
        b = await store.add_document("bob private fact", {"document_number": "ABC", "document_version": "V1"}, principal=bob)
        calls = embeddings.calls
        assert (await resolve_source_scope("依据文件编号 abc 回答。", retriever, principal=alice, epoch="epoch1")).document_ids == (a,)
        assert retriever.source_catalog_builds == 1
        assert (await resolve_source_scope("依据《Handbook》回答。", retriever, principal=alice, epoch="epoch1")).document_ids == (a,)
        assert retriever.source_catalog_hits == 1
        assert (await resolve_source_scope("依据文件编号 ABC 回答。", retriever, principal=bob, epoch="epoch1")).document_ids == (b,)
        assert retriever.source_catalog_builds == 2
        assert (await resolve_source_scope("依据文件编号 MISSING 回答。", retriever, principal=alice, epoch="epoch1")).status == "not_found_or_inaccessible"
        await store.update_document_identity(a, {"document_number": "MISSING"}, principal=alice)
        assert (await resolve_source_scope("依据文件编号 MISSING 回答。", retriever, principal=alice, epoch="epoch2")).document_ids == (a,)
        assert retriever.source_catalog_builds == 3
        assert (await resolve_source_scope("依据文件编号 ABC 回答。", retriever, principal=alice, epoch="epoch2")).status == "not_found_or_inaccessible"
        assert (await resolve_source_scope("依据文件编号 MISSING 回答。", retriever, principal=alice, filters={"page": {"$eq": 9}}, epoch="epoch2")).status == "not_found_or_inaccessible"
        # A query with no epoch obtains a fresh exact database result.
        await store.delete_document(a, principal=alice)
        assert (await resolve_source_scope("依据文件编号 MISSING 回答。", retriever, principal=alice)).status == "not_found_or_inaccessible"
        assert retriever.source_catalog_builds == 3 and embeddings.calls == calls
    finally:
        await store.close()


async def test_scoped_bm25_preserves_global_index_without_changing_rankings(settings, alice):
    settings.bm25_cached_scopes = 1
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    try:
        cid = await store.add_document("motor current is 42", principal=alice)
        await store.add_document("motor voltage is 50", principal=alice)
        old = HybridRetriever(store, settings.model_copy(update={"bm25_preserve_global_index": False}))
        new = HybridRetriever(store, settings.model_copy(update={"bm25_preserve_global_index": True}))
        for retriever in (old, new):
            first = await retriever._sparse_index(alice, None, "fixed")
            scoped = await retriever._sparse_index(alice, {"document_id": {"$eq": cid}}, "fixed")
            final = await retriever._sparse_index(alice, None, "fixed")
            assert first.search("motor", 20) == final.search("motor", 20)
            assert len(scoped.search("motor", 20)) == 1
            assert len(retriever._indexes) == 1
            if retriever is new:
                assert final is first
        assert old.sparse_cache_builds == 3
        assert new.sparse_cache_builds == 2 and new.sparse_cache_hits == 1
    finally:
        await store.close()


@pytest.mark.parametrize("matched", [[], ["doc-a", "doc-b"]])
async def test_absent_or_ambiguous_source_returns_without_retrieval_or_llm(settings, alice, matched):
    settings.corrective_source_constraint = True
    retriever = SimpleNamespace(find_source_documents=AsyncMock(return_value=matched), search=AsyncMock(), neighbor=AsyncMock())
    generator = SimpleNamespace(assess=AsyncMock(), assess_spans=AsyncMock())
    result, read, candidates, stages = await CorrectiveRAG(retriever, generator, settings).run("仅依据文件编号 ABC-01 回答。", principal=alice)
    assert result["abstained"] and not read and not candidates
    assert result["correction_trace"]["llm_calls"] == 0 and result["correction_trace"]["input_tokens"] == 0
    assert stages["source_constraint_ms"] >= 0
    retriever.search.assert_not_awaited()
    generator.assess.assert_not_awaited()
    generator.assess_spans.assert_not_awaited()


async def test_source_filters_search_neighbors_and_repair(settings, alice):
    settings.corrective_source_constraint = True
    settings.corrective_evidence_mode = "span"
    settings.corrective_citation_repair = True
    settings.corrective_citation_repair_focus = True
    source = doc("one", "最大电流为2A。", alice)
    source["metadata"]["document_number"] = "NUM-01"
    retriever = SimpleNamespace(find_source_documents=AsyncMock(return_value=["manual"]),
                                search=AsyncMock(return_value=([source], ["one"])), neighbor=AsyncMock())
    generator = SimpleNamespace(assess_spans=AsyncMock(side_effect=[
        span_assessment("sufficient", [{"text": "2A", "evidence_ids": ["E0"]}]),
        span_assessment("sufficient", [{"text": "2A", "evidence_ids": ["E1"]}]),
    ]))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("仅依据文件编号 NUM-01 回答最大电流。", principal=alice,
                                                                          filters={"kind": "manual"})
    assert not result["abstained"] and result["correction_trace"]["llm_calls"] == 2
    assert retriever.search.await_args.kwargs["filters"] == {"$and": [{"kind": "manual"}, {"document_id": {"$eq": "manual"}}]}
    assert generator.assess_spans.await_args.kwargs["repair_focus"] is True
    assert generator.assess_spans.await_args.args[1][0]["location"]["document_number"] == "NUM-01"


async def test_source_rejects_same_user_wrong_document_before_generation(settings, alice):
    settings.corrective_source_constraint = True
    source = doc("one", "other file", alice)
    retriever = SimpleNamespace(find_source_documents=AsyncMock(return_value=["wanted"]),
                                search=AsyncMock(return_value=([source], ["one"])), neighbor=AsyncMock())
    generator = SimpleNamespace(assess=AsyncMock())
    with pytest.raises(PermissionError):
        await CorrectiveRAG(retriever, generator, settings).run("依据文件编号 ABC-01 回答。", principal=alice)
    generator.assess.assert_not_awaited()


async def test_unrestricted_question_skips_source_lookup(settings, alice):
    settings.corrective_source_constraint = True
    settings.corrective_evidence_mode = "span"
    source = doc("one", "42 V", alice)
    retriever = SimpleNamespace(find_source_documents=AsyncMock(), search=AsyncMock(return_value=([source], ["one"])), neighbor=AsyncMock())
    generator = SimpleNamespace(assess_spans=AsyncMock(return_value=span_assessment("sufficient", [{"text": "42 V", "evidence_ids": ["E1"]}])))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("设备AB-10电压是多少？", principal=alice)
    assert not result["abstained"] and result["correction_trace"]["source_constraint"]["status"] == "unrestricted"
    retriever.find_source_documents.assert_not_awaited()
    assert generator.assess_spans.await_count == 1


async def test_neighbor_source_guard_rejects_other_document(settings, alice):
    settings.corrective_source_constraint = True
    settings.corrective_max_rounds = 2
    first = doc("one", "Useful heading", alice)
    first["metadata"]["document_number"] = "ABC"
    wrong = doc("wrong", "other document", alice)
    wrong["metadata"]["document_id"] = "other"
    retriever = SimpleNamespace(find_source_documents=AsyncMock(return_value=["manual"]),
                                search=AsyncMock(return_value=([first], ["one"])), neighbor=AsyncMock(return_value=wrong))
    from tests.test_corrective import assessment

    generator = SimpleNamespace(assess=AsyncMock(return_value=assessment("partial", neighbors=[{
        "source_id": "one", "direction": "next", "boundary_quote": "Useful heading"}])))
    with pytest.raises(PermissionError):
        await CorrectiveRAG(retriever, generator, settings).run("依据文件编号 ABC 回答。", principal=alice)
    assert retriever.neighbor.await_args.kwargs["filters"] == {"document_id": {"$eq": "manual"}}


async def test_comparison_requires_evidence_from_both_requested_documents(settings, alice):
    settings.corrective_source_constraint = True
    settings.corrective_evidence_mode = "span"
    settings.corrective_max_rounds = 1
    first, second = doc("one", "A is 42 V", alice), doc("two", "B is 50 V", alice)
    first["metadata"]["document_id"], second["metadata"]["document_id"] = "doc-a", "doc-b"
    first["metadata"]["document_title"], second["metadata"]["document_title"] = "A", "B"
    retriever = SimpleNamespace(find_source_documents=AsyncMock(side_effect=[["doc-a"], ["doc-b"]]),
                                search=AsyncMock(return_value=([first, second], ["one", "two"])), neighbor=AsyncMock())
    generator = SimpleNamespace(assess_spans=AsyncMock(return_value=span_assessment("sufficient", [{"text": "A is 42 V", "evidence_ids": ["E1"]}])))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("比较《A》和《B》的电压。", principal=alice)
    assert result["abstained"] and result["correction_trace"]["rounds"][0]["status"] == "partial"


def test_source_registration_api_uses_scope_and_keeps_embeddings(settings):
    from fastapi.testclient import TestClient
    from src.main import create_app

    settings.rag_mode = "corrective"
    settings.generation_backend = "openai"
    settings.corrective_source_constraint = True
    settings.corrective_evidence_mode = "span"
    embeddings = HashEmbeddings()
    store = VectorStoreManager(settings, embeddings=embeddings)
    generator = GroundedGenerator()
    generator.assess_spans = AsyncMock(return_value=span_assessment("sufficient", [{"text": "42 V", "evidence_ids": ["E1"]}]))
    with TestClient(create_app(settings, vector_store=store, generator=generator)) as client:
        alice, bob = {"X-API-Key": "alice-key"}, {"X-API-Key": "bob-key"}
        record = client.post("/ingest/file", headers=alice, files={"file": ("manual.txt", b"42 V", "text/plain")},
                             data={"document_number": "OLD-01", "document_title": "manual"})
        assert record.status_code == 200
        document = record.json()["document_id"]
        before = embeddings.calls
        assert client.patch(f"/documents/{document}/identity", headers=bob, json={"document_number": "NEW-01"}).status_code == 404
        assert client.patch(f"/documents/{document}/identity", headers=alice, json={"document_number": "NEW-01"}).status_code == 200
        assert embeddings.calls == before
        response = client.post("/query", headers=alice, json={"query": "依据文件编号 OLD-01 回答。"})
        assert response.json()["abstained"] and response.json()["correction_trace"]["llm_calls"] == 0
        response = client.post("/query", headers=alice, json={"query": "依据文件编号 NEW-01 回答。"})
        assert response.status_code == 200 and response.json()["sources"][0]["metadata"]["source"] == "manual.txt"
        assert response.json()["correction_trace"]["source_constraint"]["document_ids"] == [document]
