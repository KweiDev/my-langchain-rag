import asyncio
from unittest.mock import Mock

import pytest

from src.retrieval.vector_store import DocumentConflict, VectorStoreManager
from tests.conftest import HashEmbeddings


async def test_real_chroma_private_search_delete(settings, alice, bob, other_tenant):
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    try:
        records = {}
        for principal, text in [
            (alice, "private ALPHA medical diagnosis"),
            (bob, "private BETA medical diagnosis"),
            (other_tenant, "private GAMMA medical diagnosis"),
        ]:
            records[principal.scope] = await store.add_documents(
                [{"text": text, "metadata": {"category": "medical"}}], principal=principal
            )
        for principal in [alice, bob, other_tenant]:
            docs = await store.search("medical diagnosis", 5, principal=principal)
            assert len(docs) == 1
            assert principal.owns(docs[0]["metadata"])
        assert await store.search("medical", 5, {"user_id": {"$eq": "bob"}}, principal=alice) == []
        await store.delete_document(records[bob.scope]["document_id"], principal=alice)
        assert len(await store.search("BETA", principal=bob)) == 1
        await store.delete_document(records[alice.scope]["document_id"], principal=alice)
        assert await store.search("ALPHA", principal=alice) == []
    finally:
        await store.close()


async def test_batched_embedding_and_source_metadata(settings, alice):
    settings.ingest_batch_size = 2
    embeddings = HashEmbeddings()
    store = VectorStoreManager(settings, embeddings=embeddings)
    records = await store.add_documents(
        [{"text": str(i), "metadata": {"page": i + 1}} for i in range(5)], principal=alice
    )
    assert len(records["chunk_ids"]) == 5
    assert embeddings.calls == 3
    assert await store.ready()
    await store.close()


async def test_backend_bug_cannot_leak(settings, alice):
    client = Mock()
    client.get.return_value = {"ids": [], "metadatas": []}
    client.query.return_value = {
        "ids": [["evil"]],
        "documents": [["secret"]],
        "distances": [[0.0]],
        "metadatas": [[{"tenant_id": "tenant-a", "user_id": "bob"}]],
    }
    store = VectorStoreManager(settings, embeddings=HashEmbeddings(), client=client)
    with pytest.raises(PermissionError):
        await store.search("secret", principal=alice)


async def test_failed_batch_rolls_back_attempted_ids(settings, alice):
    client = Mock()
    client.add.side_effect = RuntimeError("storage failed")
    store = VectorStoreManager(settings, embeddings=HashEmbeddings(), client=client)
    with pytest.raises(RuntimeError):
        await store.add_documents([{"text": "x"}], principal=alice)
    assert client.delete.call_count == 1


async def test_document_is_invisible_until_single_commit_and_snapshot_is_stable(settings, alice, bob):
    class Paused(HashEmbeddings):
        def __init__(self):
            super().__init__()
            self.entered, self.release = asyncio.Event(), asyncio.Event()

        async def aembed_documents(self, texts):
            if self.calls == 1:
                self.entered.set()
                await self.release.wait()
            return await super().aembed_documents(texts)

    embeddings = Paused()
    store = VectorStoreManager(settings, embeddings=embeddings)
    task = asyncio.create_task(store.add_documents([{"text": "pump alpha"}, {"text": "pump beta"}], principal=alice))
    try:
        await asyncio.wait_for(embeddings.entered.wait(), 5)
        reader = VectorStoreManager(settings, embeddings=HashEmbeddings(), client=await store._get_client())
        async with reader.read_snapshot(alice):
            assert await reader.get_documents(principal=alice) == []
            assert await reader.search("pump", principal=alice) == []
            assert (await reader.pending_documents(principal=alice))[0]["staged_chunks"] == 1
            assert await reader.pending_documents(principal=bob) == []
            embeddings.release.set()
            result = await task
            assert len(result["chunk_ids"]) == 2
            assert await reader.get_documents(principal=alice) == []
        assert len(await reader.get_documents(principal=alice)) == 2
        assert await reader.get_documents(principal=bob) == []
    finally:
        embeddings.release.set()
        await task
        await store.close()


async def test_idempotent_retry_recovers_staged_document_and_rejects_different_content(settings, alice, bob, monkeypatch):
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    client = await store._get_client()
    original = client.update
    chunks = [{"text": "pump pressure"}, {"text": "pump limit"}]
    try:
        def failed_commit(**kwargs):
            raise RuntimeError("commit failed")
        monkeypatch.setattr(client, "update", failed_commit)
        with pytest.raises(RuntimeError, match="commit failed"):
            await store.add_documents(chunks, principal=alice, idempotency_key="upload-1")
        assert await store.get_documents(principal=alice) == []
        assert (await store.pending_documents(principal=alice))[0]["staged_chunks"] == 2
        monkeypatch.setattr(client, "update", original)
        with pytest.raises(DocumentConflict):
            await store.add_documents([{"text": "different"}], principal=alice, idempotency_key="upload-1")
        first = await store.add_documents(chunks, principal=alice, idempotency_key="upload-1")
        second = await store.add_documents(chunks, principal=alice, idempotency_key="upload-1")
        assert first["chunk_ids"] == second["chunk_ids"] and second["replayed"] and not first["replayed"]
        assert len(await store.get_documents(principal=alice)) == 2
        assert not await store.pending_documents(principal=alice)
        other = await store.add_documents(chunks, principal=bob, idempotency_key="upload-1")
        assert other["document_id"] != first["document_id"]
    finally:
        await store.close()


async def test_failed_delete_unpublishes_before_removing_chunks(settings, alice, monkeypatch):
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    try:
        saved = await store.add_documents([{"text": "pump pressure"}, {"text": "pump range"}], principal=alice)
        client = await store._get_client()
        original = client.delete

        def failed_delete(**kwargs):
            raise RuntimeError("delete interrupted")

        monkeypatch.setattr(client, "delete", failed_delete)
        with pytest.raises(RuntimeError, match="delete interrupted"):
            await store.delete_document(saved["document_id"], principal=alice)
        assert await store.search("pump", principal=alice) == []
        assert len(await store.pending_documents(principal=alice)) == 1
        monkeypatch.setattr(client, "delete", original)
        await store.delete_document(saved["document_id"], principal=alice)
        assert not await store.pending_documents(principal=alice)
    finally:
        await store.close()
