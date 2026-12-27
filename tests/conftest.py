"""Tests use dependencies installed in the selected interpreter."""

import hashlib
import math
from collections import Counter
from unittest.mock import AsyncMock

import pytest

from config.settings import Settings
from src.generation.generator import GroundedGenerator
from src.retrieval.text import tokens
from src.security.auth import Principal


class HashEmbeddings:
    """Deterministic lexical surrogate, NOT an OpenAI quality substitute."""

    def __init__(self, dimensions=64):
        self.dimensions = dimensions
        self.calls = 0

    async def aembed_documents(self, texts):
        self.calls += 1
        vectors = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for term, count in Counter(tokens(text)).items():
                digest = int(hashlib.sha256(term.encode()).hexdigest(), 16)
                vector[digest % self.dimensions] += count
            norm = math.sqrt(sum(value * value for value in vector)) or 1
            vectors.append([value / norm for value in vector])
        return vectors


def grounded_stub():
    """Supply literal claims to the corrective path without contacting a model."""
    generator = GroundedGenerator()

    async def assess(question, documents, evidence, **options):
        doc = documents[0]
        claim = {"text": doc["text"], "source_id": doc["id"], "quote": doc["text"]}
        return {"status": "sufficient", "claims": [claim], "evidence": [], "neighbors": [],
                "missing_information": "", "rewrite_query": ""}, {"input_tokens": 0, "output_tokens": 0}

    generator.assess = AsyncMock(side_effect=assess)
    return generator


@pytest.fixture
def alice():
    return Principal("tenant-a", "alice")


@pytest.fixture
def bob():
    return Principal("tenant-a", "bob")


@pytest.fixture
def other_tenant():
    return Principal("tenant-b", "alice")


@pytest.fixture
def settings(tmp_path):
    keys = {
        hashlib.sha256(key.encode()).hexdigest(): {
            "tenant_id": tenant,
            "user_id": user,
            "role": role,
        }
        for key, tenant, user, role in [
            ("alice-key", "tenant-a", "alice", "user"),
            ("bob-key", "tenant-a", "bob", "user"),
            ("other-key", "tenant-b", "alice", "user"),
            ("admin-key", "tenant-a", "admin", "admin"),
        ]
    }
    return Settings(
        _env_file=None,
        openai_api_key=None,
        vector_store_backend="chroma",
        chroma_host=None,
        auth_api_keys=keys,
        cache_enabled=False,
        chroma_persist_dir=str(tmp_path / "chroma"),
        max_chunk_size=100,
        chunk_overlap=20,
    )
