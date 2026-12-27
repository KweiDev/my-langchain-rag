from pathlib import Path

from src.retrieval.hybrid import HybridRetriever
from src.retrieval.ranking import ScopedBM25, reciprocal_rank_scores, stable_chunk_key
from src.retrieval.vector_store import VectorStoreManager
from tests.conftest import HashEmbeddings


def test_bm25_equal_scores_are_ordered_by_logical_chunk_identity(alice, bob, other_tenant):
    def document(owner, number, identifier):
        return {"tenant_id": owner.tenant_id, "user_id": owner.user_id, "document_number": number,
                "source": f"{number}.pdf", "chunk_index": 0, "text": "motor 380 V", "id": identifier}

    first = [document(alice, "A", "aaa"), document(alice, "B", "zzz"),
             document(bob, "PRIVATE", "bbb"), document(other_tenant, "OTHER", "ccc")]
    second = [document(alice, "B", "aaa"), document(alice, "A", "zzz")]
    a, b = (ScopedBM25(docs, alice, stable_ties=True) for docs in (first, second))
    assert a.count == b.count == 2
    assert [a.order_key(cid)[0] for cid in a.search("motor", 2)] == [b.order_key(cid)[0] for cid in b.search("motor", 2)]
    assert a.search_scored("motor", 2)[0][1] == a.search_scored("motor", 2)[1][1]
    assert set(a.order_keys) == {"aaa", "zzz"}
    assert a.search("motor", 1)[0] != b.search("motor", 1)[0]  # IDs changed, logical order did not.
    assert ScopedBM25(first, alice).search("motor", 1) == ["aaa"]
    assert ScopedBM25(second, alice).search("motor", 1) == ["aaa"]


def test_rrf_same_rank_score_uses_stable_order_key():
    ranks_a = (["a", "z"], ["z", "a"])
    ranks_b = (["z", "a"], ["a", "z"])
    a, b = ({"a": "logical-A", "z": "logical-B"}, {"z": "logical-A", "a": "logical-B"})
    first = reciprocal_rank_scores(ranks_a, tie_key=a.__getitem__)
    second = reciprocal_rank_scores(ranks_b, tie_key=b.__getitem__)
    assert [a[cid] for cid in first] == [b[cid] for cid in second] == ["logical-A", "logical-B"]
    assert first["a"] == first["z"] == second["a"] == second["z"]


def test_stable_order_excludes_publication_id_but_includes_scope_and_content():
    metadata = {"tenant_id": "tenant-a", "user_id": "alice", "visibility": "private",
                "source": "manual.pdf", "document_number": "A", "page": 1, "chunk_index": 2,
                "document_id": "random-1", "_rag_content_digest": "old"}
    key = stable_chunk_key(metadata, "same content")
    assert stable_chunk_key({**metadata, "document_id": "random-2", "_rag_content_digest": "new"}, "same content") == key
    assert stable_chunk_key({**metadata, "tenant_id": "tenant-b"}, "same content") != key
    assert stable_chunk_key({**metadata, "user_id": "bob"}, "same content") != key
    assert stable_chunk_key({**metadata, "chunk_index": 3}, "same content") != key
    assert stable_chunk_key(metadata, "different content") != key
    assert stable_chunk_key({k: v for k, v in metadata.items() if k != "visibility"}, "same content") == key


async def test_independent_chroma_builds_and_route_diagnostics(settings, alice, bob, other_tenant):
    rankings, storage_ids = [], []
    for run in (1, 2):
        configured = settings.model_copy(update={"chroma_persist_dir": str(Path(settings.chroma_persist_dir) / str(run)),
                                                 "retrieval_tie_breaker": "stable"})
        store = VectorStoreManager(configured, embeddings=HashEmbeddings())
        try:
            for number in (["A", "B", "C"] if run == 1 else ["C", "B", "A"]):
                await store.add_document("motor 380 V", {"document_number": number, "source": f"{number}.pdf"}, principal=alice)
            await store.add_document("motor 380 V", {"document_number": "PRIVATE"}, principal=bob)
            await store.add_document("motor 380 V", {"document_number": "OTHER"}, principal=other_tenant)
            retriever = HybridRetriever(store, configured)
            context = retriever.create_request_context(principal=alice, epoch="same", capture_rankings=True)
            docs, candidates = await retriever.search("motor", 3, principal=alice, epoch="same", request_context=context)
            names = {doc["id"]: doc["metadata"]["document_number"] for doc in docs}
            assert set(names.values()) == {"A", "B", "C"} and set(candidates) == set(names)
            routes = context.diagnostics()["searches"][0]["rankings"]
            rankings.append({route: [names[item["id"]] for item in routes[route]] for route in ("hnsw", "bm25", "rrf")})
            storage_ids.append(set(names))
            # Diagnostics are opt-in and targeted re-retrieval shares the tie rule.
            plain = retriever.create_request_context(principal=alice, epoch="same")
            await retriever.search("motor", 3, principal=alice, epoch="same", request_context=plain)
            assert "rankings" not in plain.diagnostics()["searches"][0]
            targeted, _ = await retriever.search_subqueries(["motor", "380 V"], 3, 3, principal=alice,
                                                              epoch="same", request_context=context)
            assert [doc["metadata"]["document_number"] for doc in targeted] == rankings[-1]["rrf"]
            assert len(context.diagnostics()["searches"][-1]["route_rankings"]) == 2
        finally:
            await store.close()
    assert storage_ids[0].isdisjoint(storage_ids[1])
    assert rankings[0] == rankings[1]
