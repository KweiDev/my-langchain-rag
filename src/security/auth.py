"""User ownership and tenant-local public document visibility."""

import hashlib
import hmac
import json
import math
import re
from dataclasses import dataclass

from src.ingestion.structured_document import STRUCTURE_METADATA
from src.ingestion.retrieval_context import CONTEXT_METADATA
from src.retrieval.source_constraints import DERIVED_SOURCE_FIELDS


@dataclass(frozen=True)
class Principal:
    tenant_id: str
    user_id: str
    role: str = "user"

    @property
    def scope(self) -> str:
        data = json.dumps([self.tenant_id, self.user_id], ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()

    @property
    def public_scope(self) -> str:
        return "public-" + hashlib.sha256(self.tenant_id.encode()).hexdigest()

    def owns(self, metadata: dict) -> bool:
        return (metadata.get("tenant_id"), metadata.get("user_id")) == (
            self.tenant_id,
            self.user_id,
        )

    def can_read(self, metadata: dict) -> bool:
        return self.owns(metadata) or (metadata.get("tenant_id") == self.tenant_id and is_public(metadata))


class ApiKeyRegistry:
    def __init__(self, entries: dict):
        if not entries:
            raise ValueError("AUTH_API_KEYS must contain at least one SHA256-hashed API key")
        self.entries = []
        for digest, identity in entries.items():
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("AUTH_API_KEYS keys must be lowercase SHA256 digests")
            principal = Principal(**identity)
            if (
                not isinstance(principal.tenant_id, str)
                or not principal.tenant_id
                or not isinstance(principal.user_id, str)
                or not principal.user_id
                or principal.role not in {"user", "admin"}
            ):
                raise ValueError("Invalid API key identity or role")
            self.entries.append((digest, principal))

    def authenticate(self, key: str) -> Principal:
        digest = hashlib.sha256(key.encode()).hexdigest()
        for expected, principal in self.entries:
            if hmac.compare_digest(digest, expected):
                return principal
        raise PermissionError("Invalid API key")


PUBLICATION_PROTOCOL = "_rag_publication"
PUBLICATION_COMMITTED = "_rag_committed"
PUBLICATION_DIGEST = "_rag_content_digest"
PUBLICATION_VERSION = "document-commit-v1"
PUBLIC_VISIBILITY_VERSION = "document-commit-v2"
PUBLICATION_VERSIONS = (PUBLICATION_VERSION, PUBLIC_VISIBILITY_VERSION)
VISIBILITY = "visibility"
RESERVED_METADATA = {"tenant_id", "user_id", "scope", "document_id", "text", *DERIVED_SOURCE_FIELDS,
                     PUBLICATION_PROTOCOL, PUBLICATION_COMMITTED, PUBLICATION_DIGEST, VISIBILITY, STRUCTURE_METADATA,
                     CONTEXT_METADATA}


def is_public(metadata: dict) -> bool:
    # Older callers could put arbitrary visibility labels in metadata. Only the
    # new server-controlled publication protocol grants shared access.
    return metadata.get(PUBLICATION_PROTOCOL) == PUBLIC_VISIBILITY_VERSION and metadata.get(VISIBILITY) == "public"


def validate_metadata(metadata: dict) -> dict:
    if RESERVED_METADATA.intersection(metadata):
        raise ValueError("Ownership and document identity metadata are assigned by the server")
    for key, value in metadata.items():
        if not isinstance(key, str) or not key or not isinstance(value, (str, int, float, bool)):
            raise ValueError("Metadata must contain nonempty string keys and scalar values")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Metadata numbers must be finite")
    return metadata


def scoped_filter(principal: Principal, filters: dict = None) -> dict:
    conditions = [
        {"tenant_id": {"$eq": principal.tenant_id}},
        {"user_id": {"$eq": principal.user_id}},
    ]
    if filters:
        conditions.append(filters)
    return {"$and": conditions}


def readable_filter(principal: Principal, filters: dict = None) -> dict:
    conditions = [
        {"tenant_id": {"$eq": principal.tenant_id}},
        {"$or": [{"user_id": {"$eq": principal.user_id}},
                 {"$and": [{PUBLICATION_PROTOCOL: {"$eq": PUBLIC_VISIBILITY_VERSION}},
                           {VISIBILITY: {"$eq": "public"}}]}]},
    ]
    if filters:
        conditions.append(filters)
    return {"$and": conditions}


def validate_filters(filters, depth=0):
    """Validate the supported subset of Chroma metadata filters."""
    if not isinstance(filters, dict) or not filters or len(filters) > 20 or depth > 5:
        raise ValueError("Invalid or excessively nested metadata filter")
    if len(filters) > 1:
        return {
            "$and": [validate_filters({key: value}, depth + 1) for key, value in filters.items()]
        }
    key, value = next(iter(filters.items()))
    if key in {"$and", "$or"}:
        if not isinstance(value, list) or not 2 <= len(value) <= 20:
            raise ValueError("Logical filters require 2 to 20 conditions")
        return {key: [validate_filters(item, depth + 1) for item in value]}
    if not isinstance(key, str) or not key or key.startswith("$"):
        raise ValueError("Invalid filter field")
    if not isinstance(value, dict):
        value = {"$eq": value}
    if len(value) != 1:
        raise ValueError("Use one comparison per condition")
    operator, operand = next(iter(value.items()))
    if operator not in {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin"}:
        raise ValueError("Unsupported filter comparison")
    values = operand if operator in {"$in", "$nin"} else [operand]
    if not isinstance(values, list) or not 1 <= len(values) <= 100:
        raise ValueError("Invalid filter operand")
    for item in values:
        if (
            not isinstance(item, (str, int, float, bool))
            or isinstance(item, float)
            and not math.isfinite(item)
        ):
            raise ValueError("Filter values must be finite scalars")
    if operator in {"$gt", "$gte", "$lt", "$lte"} and (
        isinstance(operand, bool) or not isinstance(operand, (int, float))
    ):
        raise ValueError("Ordered comparisons require a number")
    if operator in {"$in", "$nin"} and len({type(item) for item in values}) != 1:
        raise ValueError("Filter lists must use one scalar type")
    return {key: value}


def canonical_filter(value):
    """Canonicalize only operations whose order cannot change filter meaning."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            normalized = canonical_filter(item)
            if key in {"$and", "$or", "$in", "$nin"} and isinstance(normalized, list):
                normalized = sorted(normalized, key=lambda entry: json.dumps(entry, sort_keys=True))
            result[key] = normalized
        return result
    if isinstance(value, list):
        return [canonical_filter(item) for item in value]
    return value
