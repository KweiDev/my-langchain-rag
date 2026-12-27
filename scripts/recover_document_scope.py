"""Inspect a dirty document scope and explicitly reconcile its Redis writer state."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import RUNTIME_ENV_FILE, load_runtime_settings
from src.cache.redis_cache import RedisCache
from src.retrieval.vector_store import VectorStoreManager
from src.security.auth import Principal


async def run(args):
    settings = load_runtime_settings(args.env_file)
    principal = Principal(args.tenant, args.user or "public-recovery")
    scope = principal.public_scope if args.public else principal.scope
    cache = RedisCache(settings.redis_url, enabled=settings.cache_enabled, timeout=settings.redis_timeout_seconds)
    store = VectorStoreManager(settings)
    try:
        state = await cache.inspect_write(scope)
        pending = None if args.public else await store.pending_documents(principal=principal)
        print(json.dumps({"scope": "tenant_public" if args.public else "private", "writers": state["writers"],
                          "epoch": state["epoch"], "pending_documents": pending},
                         ensure_ascii=False, indent=2))
        if args.stage == "recover":
            if state["epoch"] != args.expected_epoch or not state["writers"]:
                raise SystemExit("Writer state changed; inspect again before recovery")
            if not await cache.recover_write(scope, args.expected_epoch):
                raise SystemExit("Recovery compare-and-set failed; inspect again")
            print("Scope recovered. Unpublished documents remain hidden; retry the original Idempotency-Key or delete the pending document explicitly.")
    finally:
        await cache.close()
        await store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("inspect", "recover"), default="inspect")
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--env-file", type=Path, default=RUNTIME_ENV_FILE)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--user")
    scope.add_argument("--public", action="store_true", help="Inspect or recover the tenant's public revision")
    parser.add_argument("--expected-epoch")
    parser.add_argument("--all-writers-stopped", action="store_true", help="Confirm all API instances that could mutate this scope are stopped")
    args = parser.parse_args()
    if args.stage == "recover" and (not args.expected_epoch or not args.all_writers_stopped):
        parser.error("Recovery requires the previously inspected epoch and confirmation that all writers are stopped")
    try:
        asyncio.run(run(args))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
