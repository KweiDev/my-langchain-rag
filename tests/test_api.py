import pytest
from fastapi.testclient import TestClient

from src.cache.redis_cache import RedisCache
from src.main import create_app
from src.retrieval.vector_store import VectorStoreManager
from tests.conftest import HashEmbeddings, grounded_stub


@pytest.fixture
def client(settings):
    store = VectorStoreManager(settings, embeddings=HashEmbeddings())
    app = create_app(settings, vector_store=store, generator=grounded_stub())
    with TestClient(app) as client:
        yield client


def headers(user):
    return {"X-API-Key": user + "-key"}


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("post", "/query", {"query": "secret"}),
        ("post", "/ingest", {"text": "secret"}),
        ("get", "/metrics", None),
        ("delete", "/cache", None),
        ("delete", "/documents/unknown", None),
        ("get", "/admin/metrics", None),
    ],
)
def test_unauthenticated_rejected(client, method, path, body):
    kwargs = {"json": body} if body else {}
    assert getattr(client, method)(path, **kwargs).status_code == 401


def test_invalid_key_rejected(client):
    assert client.get("/metrics", headers={"X-API-Key": "bad"}).status_code == 401


def test_private_documents_and_delete(client):
    a = client.post("/ingest", json={"text": "Alice private ALPHA"}, headers=headers("alice"))
    b = client.post("/ingest", json={"text": "Bob private BETA"}, headers=headers("bob"))
    assert a.status_code == b.status_code == 200
    for who, marker in [("alice", "ALPHA"), ("bob", "BETA")]:
        result = client.post("/query", json={"query": "private", "top_k": 1}, headers=headers(who))
        assert result.status_code == 200
        assert marker in result.json()["sources"][0]["text"]
    assert (
        client.delete("/documents/" + b.json()["document_id"], headers=headers("alice")).status_code
        == 200
    )
    assert client.post("/query", json={"query": "private"}, headers=headers("bob")).json()[
        "sources"
    ]
    client.delete("/documents/" + a.json()["document_id"], headers=headers("alice"))
    assert client.post("/query", json={"query": "private"}, headers=headers("alice")).json()[
        "abstained"
    ]


def test_idempotency_key_scoped_replay_and_conflict(client):
    a = {**headers("alice"), "Idempotency-Key": "upload-123"}
    first = client.post("/ingest", json={"text": "Pump pressure 42"}, headers=a)
    repeated = client.post("/ingest", json={"text": "Pump pressure 42"}, headers=a)
    assert first.status_code == repeated.status_code == 200
    assert not first.json()["replayed"] and repeated.json()["replayed"]
    assert first.json()["document_id"] == repeated.json()["document_id"]
    conflict = client.post("/ingest", json={"text": "Pump pressure 99"}, headers=a)
    assert conflict.status_code == 409
    other = client.post("/ingest", json={"text": "Pump pressure 99"}, headers={**headers("bob"), "Idempotency-Key": "upload-123"})
    assert other.status_code == 200 and other.json()["document_id"] != first.json()["document_id"]
    assert client.get("/documents/pending", headers=headers("alice")).json() == {"documents": []}
    spoof = client.post("/ingest", json={"text": "fake", "metadata": {"_rag_committed": True}}, headers=headers("alice"))
    assert spoof.status_code == 422


def test_filters_cannot_escape_private_scope(client):
    client.post("/ingest", json={"text": "Bob secret"}, headers=headers("bob"))
    result = client.post(
        "/query", json={"query": "secret", "filters": {"user_id": "bob"}}, headers=headers("alice")
    )
    assert result.status_code == 200 and result.json()["sources"] == []


def test_reject_ownership_spoof_and_bad_inputs(client):
    assert (
        client.post(
            "/ingest", json={"text": "x", "metadata": {"user_id": "bob"}}, headers=headers("alice")
        ).status_code
        == 422
    )
    for body in [
        {"query": " "},
        {"query": "x", "top_k": 0},
        {"query": "x", "filters": {"x": {"$regex": ".*"}}},
    ]:
        assert client.post("/query", json=body, headers=headers("alice")).status_code == 422


def test_admin_does_not_inherit_document_access(client):
    client.post("/ingest", json={"text": "Bob secret"}, headers=headers("bob"))
    assert (
        client.post("/query", json={"query": "secret"}, headers=headers("admin")).json()["sources"]
        == []
    )
    assert client.get("/admin/metrics", headers=headers("alice")).status_code == 403
    assert client.get("/admin/metrics", headers=headers("admin")).status_code == 200
    assert client.delete("/cache", headers=headers("alice")).status_code == 403


def test_upload_and_limits(client, settings):
    response = client.post(
        "/ingest/file",
        files={"file": ("manual.txt", b"Atlas password reset", "text/plain")},
        headers=headers("alice"),
    )
    assert response.status_code == 200
    assert response.json()["chunks_processed"] == 1
    assert (
        client.post(
            "/ingest/file", files={"file": ("old.doc", b"not docx")}, headers=headers("alice")
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/ingest/file", files={"file": ("empty.txt", b" ")}, headers=headers("alice")
        ).status_code
        == 422
    )


def test_api_cached_answer_invalidated_after_ingest(settings):
    fakeredis = pytest.importorskip("fakeredis.aioredis")
    cache = RedisCache(client=fakeredis.FakeRedis(decode_responses=True))
    app = create_app(
        settings,
        vector_store=VectorStoreManager(settings, embeddings=HashEmbeddings()),
        cache=cache,
        generator=grounded_stub(),
    )
    with TestClient(app) as client:
        client.post("/ingest", json={"text": "Atlas TTL 60 seconds."}, headers=headers("alice"))
        assert not client.post(
            "/query", json={"query": "Atlas TTL"}, headers=headers("alice")
        ).json()["cached"]
        assert client.post("/query", json={"query": "Atlas TTL"}, headers=headers("alice")).json()[
            "cached"
        ]
        client.post("/ingest", json={"text": "Atlas TTL 90 seconds."}, headers=headers("alice"))
        assert not client.post(
            "/query", json={"query": "Atlas TTL"}, headers=headers("alice")
        ).json()["cached"]


def test_upload_size_limit(client, settings):
    settings.max_upload_bytes = 4
    response = client.post(
        "/ingest/file", files={"file": ("small.txt", b"12345")}, headers=headers("alice")
    )
    assert response.status_code == 413


def test_missing_registry_refuses_startup(settings):
    settings.auth_api_keys = {}
    app = create_app(
        settings, vector_store=VectorStoreManager(settings, embeddings=HashEmbeddings())
    )
    with pytest.raises(ValueError, match="AUTH_API_KEYS"):
        with TestClient(app):
            pass
