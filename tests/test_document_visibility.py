import asyncio
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from src.cache.redis_cache import CorpusChanged, RedisCache
from src.generation.generator import GroundedGenerator
from src.main import create_app
from src.retrieval.vector_store import DocumentConflict, VectorStoreManager
from tests.conftest import HashEmbeddings, grounded_stub
from tests.test_evidence import span_assessment
from tests.test_orchestrator import make_pipeline


def test_private_public_files_and_real_cache_key_deletion(settings, alice, bob, other_tenant):
    fakeredis = pytest.importorskip("fakeredis")
    async_redis = pytest.importorskip("fakeredis.aioredis")
    server = fakeredis.FakeServer()
    redis_client = fakeredis.FakeRedis(server=server, decode_responses=True)
    cache = RedisCache(client=async_redis.FakeRedis(server=server, decode_responses=True))
    settings.cache_enabled = True
    settings.rag_mode = "corrective"
    settings.generation_backend = "openai"
    settings.corrective_evidence_mode = "span"
    settings.corrective_source_constraint = True
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    generator = GroundedGenerator()

    async def answer(question, documents, retained, **options):
        span = documents[0]["spans"][0]
        return span_assessment("sufficient", [{"text": span["text"], "evidence_ids": [span["id"]]}])

    generator.assess_spans = AsyncMock(side_effect=answer)
    headers = {name: {"X-API-Key": f"{name}-key"} for name in ("alice", "bob", "other")}
    principals = {"alice": alice, "bob": bob, "other": other_tenant}

    def upload(user, number, visibility, pressure):
        response = client.post("/ingest/file", headers=headers[user],
                               files={"file": ("manual.txt", f"校验压力为 {pressure} kPa。".encode(), "text/plain")},
                               data={"document_number": number, "visibility": visibility})
        assert response.status_code == 200, response.text
        assert response.json()["visibility"] == visibility
        return response.json()

    def question(number):
        return f"仅依据文件编号为 {number} 的资料，校验压力是多少？"

    def query(user, number, *, cached=None, pressure=None):
        response = client.post("/query", headers=headers[user], json={"query": question(number)})
        assert response.status_code == 200, response.text
        result = response.json()
        if cached is not None:
            assert result["cached"] == cached
        if pressure is None:
            assert result["abstained"] and not result["sources"] and not result["candidate_ids"]
            assert result["correction_trace"]["llm_calls"] == 0
        else:
            assert not result["abstained"] and str(pressure) in result["answer"] and result["sources"]
        return result

    def answer_key(user, number):
        principal = principals[user]
        pipeline = client.app.state.orchestrator
        key = pipeline._get_cache_key(question(number), 5, None, principal)
        return cache._keys(principal.scope, key)[1]

    with TestClient(create_app(settings, vector_store=store, cache=cache, generator=generator)) as client:
        private_a = upload("alice", "PRIV-A", "private", 42)
        private_b = upload("bob", "PRIV-B", "private", 65)
        upload("other", "OTHER-PRIVATE", "private", 99)
        query("alice", "PRIV-A", cached=False, pressure=42)
        query("bob", "PRIV-A", cached=False)
        query("other", "PRIV-A", cached=False)
        query("bob", "PRIV-B", cached=False, pressure=65)
        query("other", "OTHER-PRIVATE", cached=False, pressure=99)
        a_key, b_key, other_key = (answer_key(u, n) for u, n in
                                   (("alice", "PRIV-A"), ("bob", "PRIV-B"), ("other", "OTHER-PRIVATE")))
        assert all(redis_client.exists(key) for key in (a_key, b_key, other_key))
        assert client.delete("/documents/" + private_a["document_id"], headers=headers["alice"]).status_code == 200
        assert not redis_client.exists(a_key) and redis_client.exists(b_key) and redis_client.exists(other_key)
        query("alice", "PRIV-A", cached=False)
        query("bob", "PRIV-B", cached=True, pressure=65)

        public_a = upload("alice", "SHARED-A", "public", 88)
        assert not redis_client.exists(b_key) and redis_client.exists(other_key)
        shared_a = query("alice", "SHARED-A", cached=False, pressure=88)
        shared_b = query("bob", "SHARED-A", cached=False, pressure=88)
        for result in (shared_a, shared_b):
            assert result["retrieved_ids"] == public_a["chunk_ids"]
            assert result["sources"][0]["metadata"]["user_id"] == alice.user_id
            assert result["sources"][0]["metadata"]["visibility"] == "public"
        query("other", "SHARED-A", cached=False)
        shared_keys = [answer_key(user, "SHARED-A") for user in ("alice", "bob")]
        assert shared_keys[0] != shared_keys[1] and all(redis_client.exists(key) for key in shared_keys)
        assert client.delete("/documents/" + public_a["document_id"], headers=headers["bob"]).status_code == 403
        assert client.patch("/documents/" + public_a["document_id"] + "/identity", headers=headers["bob"],
                            json={"document_number": "BOB-RENAME"}).status_code == 404
        query("alice", "SHARED-A", cached=True, pressure=88)
        query("bob", "SHARED-A", cached=True, pressure=88)
        assert client.patch("/documents/" + public_a["document_id"] + "/identity", headers=headers["alice"],
                            json={"document_version": "V2"}).status_code == 200
        assert not any(redis_client.exists(key) for key in shared_keys)
        query("alice", "SHARED-A", cached=False, pressure=88)
        query("bob", "SHARED-A", cached=False, pressure=88)
        assert client.delete("/documents/" + public_a["document_id"], headers=headers["alice"]).status_code == 200
        assert not any(redis_client.exists(key) for key in shared_keys)
        assert redis_client.exists(other_key)
        query("alice", "SHARED-A", cached=False)
        query("bob", "SHARED-A", cached=False)
        query("bob", "PRIV-B", cached=False, pressure=65)
        query("other", "OTHER-PRIVATE", cached=True, pressure=99)
        assert client.delete("/documents/" + private_b["document_id"], headers=headers["bob"]).status_code == 200


def test_json_public_upload_and_visibility_validation(settings):
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    with TestClient(create_app(settings, vector_store=store, generator=grounded_stub())) as client:
        alice = {"X-API-Key": "alice-key"}
        result = client.post("/ingest", headers=alice, json={"text": "Shared pressure 88 kPa", "visibility": "public"})
        assert result.status_code == 200 and result.json()["visibility"] == "public"
        document_id = result.json()["document_id"]
        body = {"query": "pressure", "filters": {"document_id": document_id}}
        same_tenant = client.post("/query", headers={"X-API-Key": "bob-key"}, json=body)
        other_tenant = client.post("/query", headers={"X-API-Key": "other-key"}, json=body)
        assert same_tenant.json()["sources"][0]["metadata"]["document_id"] == document_id
        assert other_tenant.json()["abstained"] and not other_tenant.json()["sources"]
        assert client.post("/ingest", headers=alice, json={"text": "invalid", "visibility": "global"}).status_code == 422
        assert client.post("/ingest", headers=alice, json={"text": "spoof", "metadata": {"visibility": "public"}}).status_code == 422


async def test_public_mutation_blocks_same_tenant_and_rejects_stale_fills(alice, bob, other_tenant):
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    cache = RedisCache(client=fakeredis.FakeRedis(decode_responses=True))
    try:
        versions = {}
        for principal in (alice, bob, other_tenant):
            version = await cache.read_version(principal.scope, shared_scope=principal.public_scope)
            versions[principal.scope] = version
            assert await cache.store(principal.scope, "q", {"answer": principal.user_id}, version,
                                     shared_scope=principal.public_scope)
        async with cache.mutation(alice.public_scope, exclusive=True):
            for principal in (alice, bob):
                with pytest.raises(CorpusChanged):
                    await cache.read_version(principal.scope, shared_scope=principal.public_scope)
                assert not await cache.store(principal.scope, "q", {}, versions[principal.scope],
                                             shared_scope=principal.public_scope)
            assert await cache.read_version(other_tenant.scope, shared_scope=other_tenant.public_scope) == versions[other_tenant.scope]
        for principal in (alice, bob):
            assert not await cache.store(principal.scope, "q", {}, versions[principal.scope], shared_scope=principal.public_scope)
            assert not await (await cache._get_client()).exists(cache._keys(principal.scope, "q")[1])
        assert (await cache.lookup(other_tenant.scope, "q", shared_scope=other_tenant.public_scope)).value
    finally:
        await cache.close()


async def test_public_change_rejects_inflight_response(settings, alice, bob):
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    cache = RedisCache(client=fakeredis.FakeRedis(decode_responses=True))
    pipeline, vector = make_pipeline(settings, bob, cache=cache)
    entered, release = asyncio.Event(), asyncio.Event()
    original = vector.search.side_effect

    async def paused(*args, **kwargs):
        entered.set()
        await release.wait()
        return await original(*args, **kwargs)

    vector.search.side_effect = paused
    task = asyncio.create_task(pipeline.process_query("Atlas TTL", principal=bob))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        async with cache.mutation(alice.public_scope, exclusive=True):
            pass
        release.set()
        with pytest.raises(CorpusChanged):
            await task
        key = pipeline._get_cache_key("Atlas TTL", 5, None, bob)
        assert not await (await cache._get_client()).exists(cache._keys(bob.scope, key)[1])
    finally:
        release.set()
        await cache.close()


async def test_legacy_metadata_is_private_and_visibility_is_immutable(settings, alice, bob):
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    try:
        record = await store.add_documents([{"text": "private legacy"}], principal=alice, idempotency_key="legacy")
        collection = await store._get_client()
        # Simulate old user-supplied metadata that predated the visibility control.
        collection.update(ids=record["chunk_ids"], metadatas=[{"visibility": "public"}])
        assert not await store.get_documents(principal=bob)
        assert await store.get_documents(principal=alice)
        repeated = await store.add_documents([{"text": "private legacy"}], principal=alice, idempotency_key="legacy")
        assert repeated["replayed"]
        with pytest.raises(DocumentConflict):
            await store.add_documents([{"text": "private legacy"}], principal=alice, idempotency_key="legacy", visibility="public")
    finally:
        await store.close()


async def test_public_pending_upload_is_hidden_until_commit(settings, alice, bob, other_tenant, monkeypatch):
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    collection = await store._get_client()
    original_update = collection.update
    chunks = [{"text": "public pump pressure"}, {"text": "public pump range"}]
    try:
        def interrupted(**kwargs):
            raise RuntimeError("commit interrupted")

        monkeypatch.setattr(collection, "update", interrupted)
        with pytest.raises(RuntimeError, match="commit interrupted"):
            await store.add_documents(chunks, principal=alice, visibility="public", idempotency_key="public-pending")
        assert not await store.get_documents(principal=alice)
        assert not await store.get_documents(principal=bob)
        assert not await store.pending_documents(principal=bob)
        assert len(await store.pending_documents(principal=alice)) == 1
        monkeypatch.setattr(collection, "update", original_update)
        saved = await store.add_documents(chunks, principal=alice, visibility="public", idempotency_key="public-pending")
        assert {doc["id"] for doc in await store.get_documents(principal=bob)} == set(saved["chunk_ids"])
        assert not await store.get_documents(principal=other_tenant)
    finally:
        await store.close()


async def test_legacy_redis_payloads_retired_and_dirty_state_preserved(alice):
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    client = fakeredis.FakeRedis(decode_responses=True)
    cache = RedisCache(client=client)
    try:
        legacy_state = f"rag:v2:{{{alice.scope}}}:state"
        legacy_answer = f"rag:v2:{{{alice.scope}}}:answer:old"
        await client.hset(legacy_state, mapping={"epoch": "old-revision", "writers": 1})
        await client.hset(legacy_answer, mapping={"epoch": "old-revision", "payload": "old answer"})
        await client.set("unrelated", "keep")
        await cache.prepare()
        assert not await client.exists(legacy_answer) and await client.get("unrelated") == "keep"
        assert await cache.inspect_write(alice.scope) == {"epoch": "old-revision", "writers": 1}
        with pytest.raises(CorpusChanged):
            await cache.read_version(alice.scope, shared_scope=alice.public_scope)
        assert await cache.recover_write(alice.scope, "old-revision")
        assert await cache.read_version(alice.scope, shared_scope=alice.public_scope)
    finally:
        await cache.close()
