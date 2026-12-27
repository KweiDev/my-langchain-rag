import asyncio
from unittest.mock import AsyncMock

import pytest

from src.agents.orchestrator import RAGOrchestrator
from src.cache.redis_cache import CorpusChanged, RedisCache
from src.evaluation.metrics import EvaluationMetrics
from tests.conftest import grounded_stub


def make_pipeline(settings, alice, *, cache=None, delay=0):
    documents = [
            {
                "id": "one",
                "text": "Atlas cache TTL is 3600 seconds.",
                "score": 0.9,
                "metadata": {"tenant_id": alice.tenant_id, "user_id": alice.user_id},
            }
    ]

    async def search(*args, **kwargs):
        if delay:
            await asyncio.sleep(delay)
        return documents

    vector = AsyncMock()
    vector.search.side_effect = search
    vector.get_documents.return_value = documents
    pipeline = RAGOrchestrator(
        vector,
        cache or RedisCache(enabled=False),
        EvaluationMetrics(),
        grounded_stub(),
        settings,
    )
    return pipeline, vector


async def test_top_k_and_filters_reach_search(settings, alice):
    pipeline, vector = make_pipeline(settings, alice)
    result = await pipeline.process_query(
        "Atlas TTL", 2, False, {"kind": {"$eq": "manual"}}, principal=alice
    )
    assert vector.search.call_args.args[1] == settings.corrective_initial_depth
    assert vector.search.call_args.args[2] == {"kind": {"$eq": "manual"}}
    assert not result["cached"]
    assert result["sources"][0]["id"] == "one"
    assert result["latency_ms"] > 0
    assert result["evaluation_score"] is None


def test_canonical_keys_preserve_semantics_and_scope(settings, alice, bob):
    pipeline, _ = make_pipeline(settings, alice)
    key = pipeline._get_cache_key(" Atlas ", 2, {"a": 1, "b": 2}, alice)
    assert key == pipeline._get_cache_key("Atlas", 2, {"b": 2, "a": 1}, alice)
    assert key != pipeline._get_cache_key("atlas", 2, {"a": 1, "b": 2}, alice)
    assert key != pipeline._get_cache_key("Atlas", 2, {"a": 1, "b": 2}, bob)


def test_citation_repair_uses_separate_cache_fingerprint(settings, alice):
    settings.rag_mode = "corrective"
    settings.corrective_evidence_mode = "span"
    settings.corrective_span_focus = True
    baseline, _ = make_pipeline(settings, alice)
    candidate, _ = make_pipeline(settings.model_copy(update={"corrective_citation_repair": True}), alice)
    assert baseline.fingerprint != candidate.fingerprint
    focused, _ = make_pipeline(settings.model_copy(update={"corrective_citation_repair": True, "corrective_citation_repair_focus": True}), alice)
    assert focused.fingerprint not in {baseline.fingerprint, candidate.fingerprint}
    restored, _ = make_pipeline(settings.model_copy(update={"corrective_citation_repair": False}), alice)
    assert restored.fingerprint == baseline.fingerprint


async def test_retrieval_failure_not_cached(settings, alice):
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    cache = RedisCache(client=fakeredis.FakeRedis(decode_responses=True))
    pipeline, vector = make_pipeline(settings, alice, cache=cache)
    vector.search.side_effect = RuntimeError("upstream failed")
    for _ in range(2):
        with pytest.raises(RuntimeError):
            await pipeline.process_query("Atlas", principal=alice)
    assert vector.search.call_count == 2
    assert pipeline.evaluator.get_summary()["total_errors"] == 2
    assert cache.get_stats().get("writes", 0) == 0


async def test_singleflight_and_scope(settings, alice):
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    settings.cache_singleflight = True
    cache = RedisCache(client=fakeredis.FakeRedis(decode_responses=True))
    pipeline, vector = make_pipeline(settings, alice, cache=cache, delay=0.02)
    results = await asyncio.gather(
        *(pipeline.process_query("Atlas TTL", principal=alice) for _ in range(20))
    )
    assert vector.search.call_count == 1
    assert sum(result["coalesced"] for result in results) == 19
    assert len({result["answer"] for result in results}) == 1
    assert (await pipeline.process_query("Atlas TTL", principal=alice))["cached"]
    assert not pipeline._inflight


async def test_mutation_during_query_discards_stale_fill(settings, alice):
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    cache = RedisCache(client=fakeredis.FakeRedis(decode_responses=True))
    pipeline, vector = make_pipeline(settings, alice, cache=cache)
    entered, release = asyncio.Event(), asyncio.Event()
    original = vector.search.side_effect

    async def paused(*args, **kwargs):
        entered.set()
        await release.wait()
        return await original(*args, **kwargs)

    vector.search.side_effect = paused
    task = asyncio.create_task(pipeline.process_query("Atlas TTL", principal=alice))
    await entered.wait()
    async with cache.mutation(alice.scope):
        pass
    release.set()
    with pytest.raises(CorpusChanged):
        await task
    assert cache.get_stats()["discarded_stale_fills"] == 1
    key = pipeline._get_cache_key("Atlas TTL", 5, None, alice)
    assert (await cache.lookup(alice.scope, key)).value is None


async def test_uncached_query_rejects_concurrent_mutation(settings, alice):
    cache = RedisCache(enabled=False)
    pipeline, vector = make_pipeline(settings, alice, cache=cache)
    entered, release = asyncio.Event(), asyncio.Event()
    original = vector.search.side_effect

    async def blocked(*args, **kwargs):
        entered.set()
        await release.wait()
        return await original(*args, **kwargs)

    vector.search.side_effect = blocked
    task = asyncio.create_task(pipeline.process_query("Atlas TTL", principal=alice, use_cache=False))
    await entered.wait()
    async with cache.mutation(alice.scope, exclusive=True):
        with pytest.raises(CorpusChanged):
            await pipeline.process_query("Atlas TTL", principal=alice, use_cache=False)
    release.set()
    with pytest.raises(CorpusChanged):
        await task


async def test_cancellation_does_not_cancel_shared_work(settings, alice):
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    settings.cache_singleflight = True
    pipeline, vector = make_pipeline(
        settings,
        alice,
        cache=RedisCache(client=fakeredis.FakeRedis(decode_responses=True)),
        delay=0.05,
    )
    entered, release = asyncio.Event(), asyncio.Event()
    original = vector.search.side_effect

    async def blocked(*args, **kwargs):
        entered.set()
        await release.wait()
        return await original(*args, **kwargs)

    vector.search.side_effect = blocked
    first = asyncio.create_task(pipeline.process_query("Atlas TTL", principal=alice))
    await entered.wait()
    second = asyncio.create_task(pipeline.process_query("Atlas TTL", principal=alice))
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    assert not (await second)["abstained"]
    assert vector.search.call_count == 1
