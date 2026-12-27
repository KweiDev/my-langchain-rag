"""Start the RAG API with the shared runtime configuration."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse

import uvicorn

from config.settings import RUNTIME_ENV_FILE, load_runtime_settings
from src.main import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--env-file", type=Path, default=RUNTIME_ENV_FILE)
    args = parser.parse_args()
    try:
        settings = load_runtime_settings(args.env_file)
    except ValueError as exc:
        parser.error(str(exc))
    uvicorn.run(create_app(settings), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
