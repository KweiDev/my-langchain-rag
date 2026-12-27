import hashlib

import pytest

from src.security.auth import (
    ApiKeyRegistry,
    Principal,
    scoped_filter,
    validate_filters,
    validate_metadata,
)


def test_registry_fails_closed():
    with pytest.raises(ValueError):
        ApiKeyRegistry({})
    with pytest.raises(ValueError):
        ApiKeyRegistry({"plain-text": {"tenant_id": "a", "user_id": "b"}})


def test_key_identity_and_rotation():
    digest = hashlib.sha256(b"secret").hexdigest()
    registry = ApiKeyRegistry({digest: {"tenant_id": "t", "user_id": "u"}})
    assert registry.authenticate("secret") == Principal("t", "u")
    with pytest.raises(PermissionError):
        registry.authenticate("different")


def test_scopes_do_not_collide():
    assert Principal("ab", "c").scope != Principal("a", "bc").scope
    assert Principal("t", "u").scope != Principal("t2", "u").scope


@pytest.mark.parametrize("field", ["tenant_id", "user_id", "scope", "document_id", "text"])
def test_reject_forged_metadata(field):
    with pytest.raises(ValueError):
        validate_metadata({field: "victim"})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), [], None, {"nested": 1}])
def test_metadata_validation(value):
    with pytest.raises(ValueError):
        validate_metadata({"value": value})


def test_filters_are_intersected_not_overwritten(alice):
    client = {"$or": [{"user_id": "bob"}, {"tenant_id": "tenant-b"}]}
    where = scoped_filter(alice, validate_filters(client))
    assert where["$and"][:2] == [{"tenant_id": {"$eq": "tenant-a"}}, {"user_id": {"$eq": "alice"}}]
    assert where["$and"][2]["$or"][0] == {"user_id": {"$eq": "bob"}}


@pytest.mark.parametrize(
    "filters",
    [
        {"$bad": []},
        {"x": {"$regex": ".*"}},
        {"$or": []},
        {"x": {"$gt": "string"}},
        {"x": {"$in": [1, "a"]}},
        {"x": {"$eq": float("nan")}},
    ],
)
def test_invalid_filters(filters):
    with pytest.raises(ValueError):
        validate_filters(filters)
