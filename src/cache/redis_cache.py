"""Version-checked cache with independent private and tenant-public revisions."""

import asyncio
import json
import logging
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# A query depends on both revisions; Lua reads/checks them in the same operation.
CORPUS_VERSION = """
local function revision(state, seed)
  local epoch = redis.call('HGET', state, 'epoch')
  if not epoch and seed then
    epoch = seed
    redis.call('HSET', state, 'epoch', epoch)
    redis.call('HSETNX', state, 'writers', 0)
  end
  if not epoch or tonumber(redis.call('HGET', state, 'writers') or '0') > 0 then return nil end
  return epoch
end
local function corpus_version(private_state, public_state, private_seed, public_seed)
  local private_epoch = revision(private_state, private_seed)
  if not private_epoch then return nil end
  if private_state == public_state then return private_epoch end
  local public_epoch = revision(public_state, public_seed)
  if not public_epoch then return nil end
  return private_epoch .. ':' .. public_epoch
end
"""
LOOKUP = CORPUS_VERSION + """
local epoch = corpus_version(KEYS[1], KEYS[2], ARGV[1], ARGV[2])
if not epoch then return {'', ''} end
local value = redis.call('HMGET', KEYS[3], 'epoch', 'payload')
if value[1] == epoch and value[2] then return {epoch, value[2]} end
return {epoch, ''}
"""
STORE = CORPUS_VERSION + """
if corpus_version(KEYS[1], KEYS[2]) ~= ARGV[1] then return 0 end
local time = redis.call('TIME')
local now = tonumber(time[1]) * 1000 + math.floor(tonumber(time[2]) / 1000)
local expiry = now + tonumber(ARGV[3]) * 1000 + 1000
local function register(index)
  redis.call('ZREMRANGEBYSCORE', index, '-inf', now)
  redis.call('ZADD', index, expiry, KEYS[3])
  local newest = redis.call('ZREVRANGE', index, 0, 0, 'WITHSCORES')
  redis.call('PEXPIREAT', index, tonumber(newest[2]) + 1000)
end
-- Register before publishing the payload so a failed partial store cannot leave
-- an unindexed answer. The two indexes contain key names, never document text.
register(KEYS[4])
if KEYS[4] ~= KEYS[5] then register(KEYS[5]) end
redis.call('HSET', KEYS[3], 'epoch', ARGV[1], 'payload', ARGV[2])
redis.call('EXPIRE', KEYS[3], ARGV[3])
return 1
"""
PURGE_ANSWERS = """
local keys = redis.call('ZRANGE', KEYS[1], 0, 255)
if #keys == 0 then return 0 end
redis.call('UNLINK', unpack(keys))
redis.call('ZREM', KEYS[1], unpack(keys))
return #keys
"""
BEGIN_WRITE = """
redis.call('HSET', KEYS[1], 'epoch', ARGV[1])
return redis.call('HINCRBY', KEYS[1], 'writers', 1)
"""
END_WRITE = """
local writers = tonumber(redis.call('HGET', KEYS[1], 'writers') or '0')
if writers <= 0 then
  redis.call('HSET', KEYS[1], 'epoch', ARGV[1], 'writers', 1)
  return redis.error_reply('Lost mutation state; cache remains disabled')
end
redis.call('HSET', KEYS[1], 'epoch', ARGV[1])
return redis.call('HINCRBY', KEYS[1], 'writers', -1)
"""
READ_VERSION = CORPUS_VERSION + """
return corpus_version(KEYS[1], KEYS[2], ARGV[1], ARGV[2]) or ''
"""
BEGIN_EXCLUSIVE = """
if tonumber(redis.call('HGET', KEYS[1], 'writers') or '0') > 0 then return 0 end
redis.call('HSET', KEYS[1], 'epoch', ARGV[1], 'writers', 1)
return 1
"""
RECOVER_WRITE = """
if redis.call('HGET', KEYS[1], 'epoch') ~= ARGV[1] then return 0 end
if tonumber(redis.call('HGET', KEYS[1], 'writers') or '0') <= 0 then return 0 end
redis.call('HSET', KEYS[1], 'epoch', ARGV[2], 'writers', 0)
return 1
"""
MIGRATE_DIRTY = """
if redis.call('EXISTS', KEYS[1]) == 0 then
  redis.call('HSET', KEYS[1], 'epoch', ARGV[1], 'writers', ARGV[2])
end
return 1
"""


class CacheUnavailable(RuntimeError):
    pass


class CorpusChanged(CacheUnavailable):
    """A read or write cannot safely use the current document version."""


@dataclass
class CacheLookup:
    epoch: str = None
    value: dict = None


class RedisCache:
    def __init__(
        self,
        url="redis://127.0.0.1:6379",
        ttl=3600,
        enabled=True,
        max_connections=50,
        timeout=0.5,
        client=None,
    ):
        self.url, self.ttl, self.enabled = url, ttl, enabled
        self.max_connections, self.timeout = max_connections, timeout
        self._client = client
        self.counters = Counter()
        self._local_epochs = {}
        self._local_writers = Counter()
        self._prepared = False
        self._prepare_lock = asyncio.Lock()

    async def _get_client(self):
        if self._client is None:
            from redis.asyncio import Redis
            from redis.asyncio.retry import Retry
            from redis.backoff import NoBackoff

            self._client = Redis.from_url(
                self.url,
                decode_responses=True,
                max_connections=self.max_connections,
                socket_connect_timeout=self.timeout,
                socket_timeout=self.timeout,
                health_check_interval=30,
                retry=Retry(NoBackoff(), 0),
            )
        return self._client

    @staticmethod
    def _keys(scope, key=None):
        # The public and private state/index keys must be on the same Redis slot.
        prefix = "rag:v3:{rag-visibility}:" + scope + ":"
        return prefix + "state", prefix + "answer:" + (key or "")

    @staticmethod
    def _index(scope):
        return "rag:v3:{rag-visibility}:" + scope + ":answers"

    async def prepare(self):
        """Retire legacy answer payloads and carry forward any dirty writer state."""
        if not self.enabled or self._prepared:
            return
        async with self._prepare_lock:
            if self._prepared:
                return
            client = await self._get_client()
            async for key in client.scan_iter(match="rag:v2:{*}:state", count=256):
                epoch, writers = await client.hmget(key, "epoch", "writers")
                if int(writers or 0) > 0:
                    scope = key[len("rag:v2:{"):-len("}:state")]
                    await client.eval(MIGRATE_DIRTY, 1, self._keys(scope)[0], epoch or uuid.uuid4().hex, writers)
            batch = []
            async for key in client.scan_iter(match="rag:v2:{*}:answer:*", count=256):
                batch.append(key)
                if len(batch) == 256:
                    await client.unlink(*batch)
                    batch.clear()
            if batch:
                await client.unlink(*batch)
            self._prepared = True

    async def lookup(self, scope, key, *, shared_scope=None):
        if not self.enabled:
            return CacheLookup()
        try:
            await self.prepare()
            client = await self._get_client()
            state, result = self._keys(scope, key)
            shared = self._keys(shared_scope or scope)[0]
            epoch, payload = await client.eval(LOOKUP, 3, state, shared, result, uuid.uuid4().hex, uuid.uuid4().hex)
            self.counters["hits" if payload else "misses"] += 1
            return CacheLookup(epoch or None, json.loads(payload) if payload else None)
        except Exception:
            self.counters["errors"] += 1
            logger.warning("Cache lookup unavailable; bypassing cache")
            return CacheLookup()

    async def store(self, scope, key, value, epoch, *, shared_scope=None):
        if not self.enabled or not epoch:
            return False
        try:
            await self.prepare()
            client = await self._get_client()
            state, result = self._keys(scope, key)
            shared_scope = shared_scope or scope
            written = await client.eval(
                STORE,
                5,
                state,
                self._keys(shared_scope)[0],
                result,
                self._index(scope),
                self._index(shared_scope),
                epoch,
                json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                self.ttl,
            )
            self.counters["writes" if written else "discarded_stale_fills"] += 1
            return bool(written)
        except Exception:
            self.counters["errors"] += 1
            logger.warning("Cache write unavailable")
            return False

    async def _mutate_state(self, scope, script):
        if not self.enabled:
            return
        try:
            await self.prepare()
            client = await self._get_client()
            return await client.eval(script, 1, self._keys(scope)[0], uuid.uuid4().hex)
        except Exception as exc:
            self.counters["errors"] += 1
            raise CacheUnavailable(
                "Redis is required to invalidate cached document versions"
            ) from exc

    async def read_version(self, scope, *, shared_scope=None):
        """Obtain a stable corpus generation, independent of answer-cache use."""
        if not self.enabled:
            scopes = (scope, shared_scope) if shared_scope and shared_scope != scope else (scope,)
            if any(self._local_writers[item] for item in scopes):
                raise CorpusChanged("Documents are being updated; retry the request")
            return ":".join(self._local_epochs.setdefault(item, uuid.uuid4().hex) for item in scopes)
        try:
            await self.prepare()
            client = await self._get_client()
            epoch = await client.eval(READ_VERSION, 2, self._keys(scope)[0], self._keys(shared_scope or scope)[0],
                                      uuid.uuid4().hex, uuid.uuid4().hex)
        except Exception as exc:
            self.counters["errors"] += 1
            raise CacheUnavailable("Cannot verify the current document version") from exc
        if not epoch:
            raise CorpusChanged("Documents are being updated; retry the request")
        return epoch

    async def verify_version(self, scope, expected, *, shared_scope=None):
        if await self.read_version(scope, shared_scope=shared_scope) != expected:
            raise CorpusChanged("Documents changed during the request; retry using the new version")

    async def recover_write(self, scope, expected_epoch):
        """Operator-only compare-and-set recovery after all writers are stopped."""
        if not self.enabled or not expected_epoch:
            raise ValueError("Recovery requires Redis and the inspected epoch")
        state = await self.inspect_write(scope)
        if state["epoch"] != expected_epoch or not state["writers"]:
            return False
        await self._purge(scope)
        client = await self._get_client()
        return bool(await client.eval(RECOVER_WRITE, 1, self._keys(scope)[0], expected_epoch, uuid.uuid4().hex))

    async def inspect_write(self, scope):
        if not self.enabled:
            return {"epoch": self._local_epochs.get(scope), "writers": self._local_writers[scope]}
        await self.prepare()
        client = await self._get_client()
        epoch, writers = await client.hmget(self._keys(scope)[0], "epoch", "writers")
        return {"epoch": epoch, "writers": int(writers or 0)}

    async def _purge(self, scope):
        """Remove only indexed answer payloads while the affected revision is dirty."""
        try:
            client = await self._get_client()
            while await client.eval(PURGE_ANSWERS, 1, self._index(scope)):
                pass
        except Exception as exc:
            raise CacheUnavailable("Cannot remove affected Redis answer payloads") from exc

    @asynccontextmanager
    async def mutation(self, scope, *, exclusive=False):
        # Fail before changing documents if invalidation cannot be guaranteed.
        if self.enabled:
            started = await self._mutate_state(scope, BEGIN_EXCLUSIVE if exclusive else BEGIN_WRITE)
            if exclusive and not started:
                raise CorpusChanged("Another document mutation is active; retry the request")
        else:
            if exclusive and self._local_writers[scope]:
                raise CorpusChanged("Another document mutation is active; retry the request")
            self._local_writers[scope] += 1
            self._local_epochs[scope] = uuid.uuid4().hex
        try:
            if self.enabled:
                await self._purge(scope)
            yield
        finally:
            # A crashed writer keeps its scope dirty until explicit recovery.
            if self.enabled:
                await self._mutate_state(scope, END_WRITE)
            else:
                self._local_writers[scope] -= 1
                self._local_epochs[scope] = uuid.uuid4().hex

    async def clear(self, scope):
        async with self.mutation(scope, exclusive=True):
            pass

    async def ready(self):
        if not self.enabled:
            return True
        await self.prepare()
        return bool(await (await self._get_client()).ping())

    def get_stats(self):
        return dict(self.counters)

    async def close(self):
        if self._client:
            await self._client.aclose()
