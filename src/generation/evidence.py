"""Request-local evidence IDs backed by exact original character ranges."""

import re
import unicodedata
from dataclasses import dataclass


def spans(text, limit=360, target=160):
    """Partition text without changing any source characters or numeric values."""
    boundaries = [match.end() for match in re.finditer(r"[。！？；!?]\s*|\.\s+|\n+", text)]
    if not boundaries or boundaries[-1] != len(text):
        boundaries.append(len(text))
    start = 0
    while start < len(text):
        candidates = [end for end in boundaries if start < end <= start + limit]
        preferred = [end for end in candidates if end >= start + target]
        end = preferred[0] if preferred else candidates[-1] if candidates else min(start + limit, len(text))
        # A very short leading line is usually a heading; keep it with the next
        # complete line if it fits the same window.
        if end - start < 24 and end < len(text):
            next_end = next((point for point in boundaries if end < point <= start + limit), None)
            if next_end is not None:
                end = next_end
        if text[start:end].strip():
            yield start, end
        start = end


@dataclass(frozen=True)
class EvidenceSpan:
    id: str
    source_id: str
    start_char: int
    end_char: int
    quote: str

    def citation(self):
        return {"evidence_id": self.id, "source_id": self.source_id, "start_char": self.start_char,
                "end_char": self.end_char, "quote": self.quote}


class EvidenceRegistry:
    def __init__(self):
        self._ranges = {}

    def add(self, source_id, start, end, text):
        key = (source_id, start, end)
        if key not in self._ranges:
            self._ranges[key] = EvidenceSpan(f"E{len(self._ranges) + 1}", source_id, start, end, text[start:end])
        return self._ranges[key]

    def view(self, documents, retained, seen):
        visible, current, new_documents, previous = {}, {}, [], []
        for document in documents:
            cid, text = document["id"], document["text"]
            current[cid] = text
            items = [self.add(cid, start, end, text) for start, end in spans(text)]
            visible.update((item.id, item) for item in items)
            new_documents.append({"location": document.get("location", {}),
                                  "spans": [{"id": item.id, "text": item.quote} for item in items]})
        for evidence in retained:
            cid, quote = evidence["source_id"], evidence["quote"]
            text = seen[cid]["text"]
            start = evidence.get("start_char")
            if not isinstance(start, int) or text[start:start + len(quote)] != quote:
                start = text.find(quote)
            if start < 0:
                continue
            item = self.add(cid, start, start + len(quote), text)
            visible[item.id] = item
            previous.append({"id": item.id, "text": item.quote})
        return EvidenceView(visible, current, new_documents, previous)


@dataclass
class EvidenceView:
    visible: dict
    current: dict
    documents: list
    retained: list

    def resolve(self, payload):
        """Resolve only IDs visible in this call; never trust an invented quote."""
        errors, claims, retained, neighbors = [], [], [], []

        def resolve_ids(ids, kind):
            citations = []
            for eid in dict.fromkeys(ids):
                item = self.visible.get(eid)
                if item is None:
                    errors.append({"kind": kind, "reason": "unknown_evidence_id", "evidence_id": eid})
                else:
                    citations.append(item.citation())
            return citations

        for claim in payload["claims"]:
            citations = resolve_ids(claim["evidence_ids"], "claim")
            if not citations:
                errors.append({"kind": "claim", "reason": "missing_evidence"})
                continue
            primary = citations[0]
            claims.append({"text": claim["text"], "source_id": primary["source_id"],
                           "quote": primary["quote"], "citations": citations})
        retained = resolve_ids(payload["evidence_ids"], "retention")
        for hint in payload["neighbors"]:
            item = self.visible.get(hint["evidence_id"])
            if item is None or item.source_id not in self.current:
                errors.append({"kind": "neighbor", "reason": "unknown_current_evidence"})
                continue
            text = self.current[item.source_id]
            if hint["direction"] == "previous":
                quote = text[item.start_char:min(item.end_char, 160)]
            else:
                quote = text[max(item.start_char, len(text) - 160):item.end_char]
            if quote.strip():
                neighbors.append({"source_id": item.source_id, "direction": hint["direction"], "boundary_quote": quote})
            else:
                errors.append({"kind": "neighbor", "reason": "span_not_at_boundary"})
        return {**payload, "claims": claims, "evidence": retained, "neighbors": neighbors,
                "citation_errors": errors}


def claim_citations(claim):
    """Legacy claims have one quote; span claims may cite several original ranges."""
    return claim.get("citations", [claim])


def _table_headers(text):
    """Recognize explicit pipe-table model headers; never infer a table across prose."""
    rows = list(re.finditer(r"(?m)^[ \t]*\|[^\r\n]*\|[ \t]*(?=\r?$)", text))
    header = None
    previous_end = 0
    for row in rows:
        if text[previous_end:row.start()].strip():
            header = None
        previous_end = row.end()
        cells = [cell.strip() for cell in row.group().split("|") if cell.strip()]
        if len(cells) < 2:
            continue
        label = unicodedata.normalize("NFKC", cells[0]).casefold()
        if label in {"型号", "产品型号", "规格", "规格型号", "model", "model no.", "model number"}:
            models = [cell for cell in cells[1:] if re.fullmatch(r"(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9][A-Za-z0-9._/-]*", cell)]
            header = (row.start(), row.end(), models) if models else None
            continue
        if header:
            yield header, (row.start(), row.end())


def attach_table_context(claim, current):
    """Attach a necessary model-column header from the same visible raw table.

    The model's claim and chosen citations remain intact. This deterministic
    context is labeled separately and has exact source offsets.
    """
    if not isinstance(claim, dict) or not claim.get("citations"):
        return claim, []
    citations = claim_citations(claim)
    answer = unicodedata.normalize("NFKC", claim["text"]).casefold()
    headers, additions = set(), []
    for citation in citations:
        cid = citation.get("source_id")
        doc = current.get(cid)
        start, end = citation.get("start_char"), citation.get("end_char")
        if doc is None or type(start) is not int or type(end) is not int:
            continue
        text = doc["text"]
        if not 0 <= start < end <= len(text) or text[start:end] != citation.get("quote"):
            continue
        for (hstart, hend, models), (rstart, rend) in _table_headers(text):
            if not (start <= rstart and rend <= end):
                continue
            matching = [model for model in models if re.search(
                r"(?<![a-z0-9._/-])" + re.escape(unicodedata.normalize("NFKC", model).casefold()) + r"(?![a-z0-9._/-])", answer
            )]
            if len(matching) != 1:
                continue
            key = (cid, hstart, hend)
            if key in headers or any(c.get("source_id") == cid and type(c.get("start_char")) is int
                                     and type(c.get("end_char")) is int and c["start_char"] <= hstart
                                     and c["end_char"] >= hend for c in citations):
                continue
            headers.add(key)
            additions.append({"source_id": cid, "start_char": hstart, "end_char": hend,
                              "quote": text[hstart:hend], "context_role": "table_header"})
    if not additions:
        return claim, []
    return {**claim, "citations": [*citations, *additions]}, additions
