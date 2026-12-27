import asyncio

import pytest

from src.cache.redis_cache import BEGIN_WRITE, CacheUnavailable, CorpusChanged, RedisCache


@pytest.fixture
def redis_client():
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    return fakeredis.FakeRedis(decode_responses=True)


@pytest.fixture
def cache(redis_client):
    return RedisCache(client=redis_client)


async def test_lua_scopes_ttl_and_stale_fill(cache, redis_client, alice, bob):
    a = await cache.lookup(alice.scope, "same")
    b = await cache.lookup(bob.scope, "same")
    assert await cache.store(alice.scope, "same", {"answer": "private"}, a.epoch)
    assert (await cache.lookup(alice.scope, "same")).value["answer"] == "private"
    assert (await cache.lookup(bob.scope, "same")).value is None
    assert await redis_client.ttl(cache._keys(alice.scope, "same")[1]) > 0
    await cache.clear(alice.scope)
    assert (await cache.lookup(alice.scope, "same")).value is None
    assert not await cache.store(alice.scope, "same", {"answer": "old"}, a.epoch)
    assert await cache.store(bob.scope, "same", {"answer": "bob"}, b.epoch)


async def test_mutation_blocks_cache_and_changes_revision(cache, alice):
    before = await cache.lookup(alice.scope, "x")
    async with cache.mutation(alice.scope):
        assert (await cache.lookup(alice.scope, "x")).epoch is None
        assert not await cache.store(alice.scope, "x", {}, before.epoch)
        async with cache.mutation(alice.scope):
            assert (await cache.lookup(alice.scope, "x")).epoch is None
        assert (await cache.lookup(alice.scope, "x")).epoch is None
    after = await cache.lookup(alice.scope, "x")
    assert after.epoch and after.epoch != before.epoch
    assert not await cache.store(alice.scope, "x", {}, before.epoch)


async def test_evicted_state_cannot_revive_old_payload(cache, redis_client, alice):
    old = await cache.lookup(alice.scope, "x")
    await cache.store(alice.scope, "x", {"old": True}, old.epoch)
    await redis_client.delete(cache._keys(alice.scope)[0])
    fresh = await cache.lookup(alice.scope, "x")
    assert fresh.value is None and fresh.epoch != old.epoch


async def test_crashed_writer_leaves_scope_uncacheable(cache, alice):
    await cache._mutate_state(alice.scope, BEGIN_WRITE)
    lookup = await cache.lookup(alice.scope, "x")
    assert lookup.epoch is None
    assert not await cache.store(alice.scope, "x", {"unsafe": True}, lookup.epoch)


async def test_lookup_and_mutation_are_atomic(cache, alice):
    before = await cache.lookup(alice.scope, "x")
    await cache.store(alice.scope, "x", {"old": True}, before.epoch)
    entered, release = asyncio.Event(), asyncio.Event()

    async def writer():
        async with cache.mutation(alice.scope):
            entered.set()
            await release.wait()

    task = asyncio.create_task(writer())
    await entered.wait()
    assert all(
        item.value is None
        for item in await asyncio.gather(*(cache.lookup(alice.scope, "x") for _ in range(20)))
    )
    release.set()
    await task
    assert (await cache.lookup(alice.scope, "x")).value is None


async def test_redis_outage_reads_bypass_writes_fail_closed(alice):
    class Broken:
        async def eval(self, *args):
            raise ConnectionError("offline")

    cache = RedisCache(client=Broken())
    assert (await cache.lookup(alice.scope, "x")).epoch is None
    with pytest.raises(CacheUnavailable):
        async with cache.mutation(alice.scope):
            pytest.fail("Must fail before mutating documents")


async def test_invalidation_does_not_scan_other_scopes(cache, redis_client, alice, bob):
    for principal in [alice, bob]:
        lookup = await cache.lookup(principal.scope, "x")
        await cache.store(principal.scope, "x", {"scope": principal.scope}, lookup.epoch)
    await cache.clear(alice.scope)
    assert (await cache.lookup(bob.scope, "x")).value["scope"] == bob.scope
    assert await cache.ready()


async def test_lost_dirty_state_fails_closed_at_commit(cache, redis_client, alice):
    with pytest.raises(CacheUnavailable):
        async with cache.mutation(alice.scope):
            await redis_client.delete(cache._keys(alice.scope)[0])
            await cache.lookup(alice.scope, "x")
    assert (await cache.lookup(alice.scope, "x")).epoch is None


async def test_exclusive_mutation_and_version_guard(cache, alice, bob):
    version = await cache.read_version(alice.scope)
    async with cache.mutation(alice.scope, exclusive=True):
        with pytest.raises(CorpusChanged):
            async with cache.mutation(alice.scope, exclusive=True):
                pytest.fail("Concurrent mutation allowed")
        with pytest.raises(CorpusChanged):
            await cache.read_version(alice.scope)
        assert await cache.read_version(bob.scope)
    with pytest.raises(CorpusChanged):
        await cache.verify_version(alice.scope, version)
    await cache._mutate_state(alice.scope, BEGIN_WRITE)
    old = await cache.inspect_write(alice.scope)
    assert not await cache.recover_write(alice.scope, "wrong-epoch")
    assert await cache.recover_write(alice.scope, old["epoch"])
    assert await cache.read_version(alice.scope) != old["epoch"]
