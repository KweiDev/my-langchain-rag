"""Print a new API key once, plus its server-side hashed identity entry."""

import argparse
import hashlib
import json
import secrets
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--role", choices=["user", "admin"], default="user")
    parser.add_argument("--register", action="store_true", help="Merge the hashed key directly into the local .env")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    key = "rag_" + secrets.token_urlsafe(32)
    entry = {hashlib.sha256(key.encode()).hexdigest(): {
        "tenant_id": args.tenant, "user_id": args.user, "role": args.role}}
    if args.register:
        from dotenv import dotenv_values, set_key

        if not args.env_file.is_file():
            parser.error(f"Create {args.env_file} from .env.example first")
        current = dotenv_values(args.env_file, interpolate=False)
        registry = json.loads(current.get("AUTH_API_KEYS") or "{}")
        if not isinstance(registry, dict):
            parser.error("AUTH_API_KEYS must be a JSON object")
        registry.update(entry)
        set_key(str(args.env_file), "AUTH_API_KEYS", json.dumps(registry, ensure_ascii=False, separators=(",", ":")), quote_mode="always")
        print("Hashed key registered in the local AUTH_API_KEYS configuration.")
    print("X-API-Key: " + key)
    print(
        "Merge this entry into AUTH_API_KEYS; do not store the plaintext key in the server configuration:"
    )
    print(
        json.dumps(
            entry,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
