"""Deterministic resolution of explicitly requested document identities."""

import re
import unicodedata
from dataclasses import dataclass


SOURCE_CONSTRAINT_VERSION = "explicit-document-scope-v3-epoch-catalog"
SOURCE_FIELDS = ("source", "document_title", "document_number", "document_version")
SOURCE_KEYS = {"source": "source_key", "document_title": "document_title_key",
               "document_number": "document_number_key", "document_version": "document_version_key"}
DERIVED_SOURCE_FIELDS = frozenset((*SOURCE_KEYS.values(), "source_title_key"))
REFERENCE_KEYS = {"source": ("source_key",), "document_number": ("document_number_key",),
                  "document_title": ("document_title_key", "source_title_key", "source_key")}


def normalize_source(value):
    if not isinstance(value, str):
        return ""
    normalized = unicodedata.normalize("NFKC", value).translate(str.maketrans("–—−", "---"))
    normalized = " ".join(normalized.split()).casefold()
    if re.fullmatch(r"(?:gb(?:/[tz])?|iso|iec|din|en|astm|jb/t|hg/t)\s*\d+(?:\.\d+)*(?:\s*-\s*\d{4})?", normalized):
        normalized = re.sub(r"\s+", "", normalized)
    return normalized


def source_metadata(metadata):
    """Derive exact lookup keys from registered metadata, never from body text."""
    result = {key: normalize_source(metadata.get(field)) for field, key in SOURCE_KEYS.items()}
    filename = result["source_key"]
    result["source_title_key"] = re.sub(r"\.(?:pdf|docx|txt)$", "", filename)
    return {key: value for key, value in result.items() if value}


def intersect_filters(*conditions):
    active = [condition for condition in conditions if condition]
    if not active:
        return None
    return active[0] if len(active) == 1 else {"$and": active}


@dataclass(frozen=True)
class SourceReference:
    field: str
    value: str
    version: str | None = None

    def matches(self, metadata):
        if self.field == "document_id":
            matched = metadata.get("document_id") == self.value
        else:
            keys = source_metadata(metadata)
            matched = normalize_source(self.value) in {keys.get(key) for key in REFERENCE_KEYS[self.field]}
        return matched and (not self.version or normalize_source(metadata.get("document_version")) == normalize_source(self.version))

    def where(self):
        if self.field == "document_id":
            return {"document_id": {"$eq": self.value}}
        # Query registered normalized keys, plus exact legacy metadata fields.
        key = normalize_source(self.value)
        fields = {
            "source": ("source_key", "source"),
            "document_number": ("document_number_key", "document_number"),
            "document_title": ("document_title_key", "source_title_key", "source_key", "document_title", "source"),
        }[self.field]
        conditions = [{field: {"$eq": key}} for field in fields if field in DERIVED_SOURCE_FIELDS]
        for field in fields:
            if field not in DERIVED_SOURCE_FIELDS:
                conditions.append({field: {"$eq": self.value}})
                if key != self.value:
                    conditions.append({field: {"$eq": key}})
        if self.field == "document_title" and not re.search(r"\.(?:pdf|docx|txt)$", key):
            conditions.extend({"source": {"$eq": self.value + suffix}} for suffix in (".pdf", ".docx", ".txt"))
        where = {"$or": conditions}
        if self.version:
            where = intersect_filters(where, {"$or": [
                {"document_version_key": {"$eq": normalize_source(self.version)}},
                {"document_version": {"$eq": self.version}},
            ]})
        return where


class SourceCatalog:
    """Compact, exact aliases for one authorized metadata snapshot."""

    def __init__(self):
        self._aliases = {}
        self._identities = set()

    def add(self, metadata):
        document_id = metadata.get("document_id")
        if not isinstance(document_id, str) or not document_id:
            return
        # A document normally repeats the same identity on each chunk. Dedup
        # identity variants before normalization; preserve genuine ambiguities.
        identity = (document_id, *(metadata.get(field) for field in SOURCE_FIELDS))
        if identity in self._identities:
            return
        self._identities.add(identity)
        keys = source_metadata(metadata)
        version = keys.get("document_version_key", "")
        aliases = [("document_id", document_id)]
        aliases.extend((field, keys[key]) for field, field_keys in REFERENCE_KEYS.items()
                       for key in field_keys if key in keys)
        for alias in aliases:
            documents = self._aliases.setdefault(alias, {})
            documents.setdefault(document_id, set()).add(version)

    def find(self, reference):
        key = reference.value if reference.field == "document_id" else normalize_source(reference.value)
        candidates = self._aliases.get((reference.field, key), {})
        version = normalize_source(reference.version) if reference.version else None
        return sorted(document_id for document_id, versions in candidates.items()
                      if version is None or version in versions)[:2]


# A model or standard identifier mentioned as a subject is a retrieval term.
# Only explicit document-reference grammar introduces a hard source scope.
_SOURCE_VERB = r"(?:仅依据|只依据|只根据|仅根据|仅从|只从|仅基于|只基于|基于|依据|根据|按照|参照|引用|查阅|在|仅使用|只使用|比较|对比|从|以)\s*"
_TITLE = re.compile(_SOURCE_VERB + r"(?P<titles>《[^》\n]{1,240}》(?:\s*(?:和|与|及|、|以及)\s*《[^》\n]{1,240}》){0,7})")
_NUMBER = re.compile(_SOURCE_VERB + r"(?:文件|文档|资料|标准)?\s*(?:编号|文号|文件号|标准号)\s*(?:为|是|[:：])?\s*"
                                 r"(?P<value>《[^》\n]{1,120}》|[\"“][^\"”\n]{1,120}[\"”]|(?:GB(?:/[TZ])?|ISO|IEC|DIN|EN|ASTM|JB/T|HG/T)\s+\d+(?:\.\d+)*(?:\s*[-–—]\s*\d{4})?|[A-Za-z0-9][A-Za-z0-9._/\-–—]{0,119})", re.IGNORECASE)
_FILENAME = re.compile(_SOURCE_VERB + r"(?:文件\s*)?(?P<value>[^\s《》\"“”：:；;，,。！？?]{1,180}\.(?:pdf|docx|txt))(?=$|[^A-Za-z0-9.])", re.IGNORECASE)
_STANDARD = re.compile(r"(?:仅依据|只依据|只根据|仅根据|仅基于|只基于|基于|依据|根据|按照|参照)\s*(?:标准\s*)?"
                       r"(?P<value>(?:GB(?:/[TZ])?|ISO|IEC|DIN|EN|ASTM|JB/T|HG/T)\s*\d+(?:\.\d+)*(?:\s*[-–—]\s*\d{4})?)", re.IGNORECASE)
_VERSION = re.compile(r"(?:\s*[,，(（]\s*|\s+)(?:版本|版次)\s*(?:为|是|[:：])?\s*(?P<value>[A-Za-z0-9][A-Za-z0-9._\-–—]{0,39})")


def parse_source_references(question, filters=None):
    question = unicodedata.normalize("NFKC", question)
    references, exclusive = [], []

    def add(match, *items):
        references.extend(items)
        if match.group().startswith(("仅依据", "只依据", "仅根据", "只根据", "仅使用", "只使用", "仅从", "只从", "仅基于", "只基于")):
            exclusive.extend(items)

    for match in _TITLE.finditer(question):
        titles = re.findall(r"《([^》]+)》", match["titles"])
        version = _VERSION.match(question, match.end()) if len(titles) == 1 else None
        add(match, *(SourceReference("document_title", title, version["value"] if version else None) for title in titles))
    for match in _NUMBER.finditer(question):
        version = _VERSION.match(question, match.end())
        add(match, SourceReference("document_number", match["value"].strip('《》\"“” '), version["value"] if version else None))
    for match in _FILENAME.finditer(question):
        add(match, SourceReference("source", match["value"]))
    for match in _STANDARD.finditer(question):
        add(match, SourceReference("document_number", match["value"]))

    # An explicit "only use this document" clause defines the source boundary.
    # Standards mentioned in the subsequent technical question remain query terms.
    if exclusive:
        references = exclusive

    # Existing API filters already express mandatory conjunctions. Preserve OR,
    # IN and other filter semantics; derive references only from strict equality.
    def required_equalities(condition):
        if not condition:
            return
        for field, operand in condition.items():
            if field == "$and":
                for part in operand:
                    yield from required_equalities(part)
            elif field in {"document_id", "source", "document_title", "document_number"}:
                value = operand.get("$eq") if isinstance(operand, dict) else operand
                if isinstance(value, str) and value.strip():
                    yield SourceReference(field, value)

    references.extend(required_equalities(filters))
    return tuple(dict.fromkeys(references))


@dataclass(frozen=True)
class SourceScope:
    status: str
    references: tuple = ()
    document_ids: tuple = ()
    filters: dict | None = None
    requires_all: bool = False
    bindings: tuple = ()

    def permits(self, metadata):
        document = metadata.get("document_id")
        return document in self.document_ids and all(reference.matches(metadata) for identity, reference in self.bindings if identity == document)

    def details(self):
        return {"status": self.status, "references": [{"field": ref.field, "value": ref.value, "version": ref.version}
                                                       for ref in self.references],
                "document_ids": list(self.document_ids), "requires_all": self.requires_all}


async def resolve_source_scope(question, retriever, *, principal, filters=None, epoch=None):
    references = parse_source_references(question, filters)
    if not references:
        return SourceScope("unrestricted", filters=filters)
    identifiers, bindings = [], []
    for reference in references:
        matches = await retriever.find_source_documents(reference, principal=principal, filters=filters, epoch=epoch)
        if not matches:
            return SourceScope("not_found_or_inaccessible", references)
        if len(matches) != 1:
            return SourceScope("ambiguous", references)
        identifiers.extend(matches)
        bindings.append((matches[0], reference))
    identifiers = tuple(sorted(set(identifiers)))
    restriction = {"document_id": {"$eq": identifiers[0]} if len(identifiers) == 1 else {"$in": list(identifiers)}}
    requires_all = len(identifiers) > 1 and bool(re.search(r"比较|对比|分别|各自|差异|不同", question))
    return SourceScope("matched", references, identifiers, intersect_filters(filters, restriction), requires_all, tuple(bindings))
