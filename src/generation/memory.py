"""Bounded request-local evidence ledger for cross-round reading."""

from collections import defaultdict
from dataclasses import dataclass, field

from src.generation.evidence import _table_headers


EVIDENCE_MEMORY_VERSION = "validated-span-round-robin-v1"
ADAPTIVE_MEMORY_VERSION = "validated-span-adaptive-order-v2"


@dataclass
class MemoryEntry:
    citation: dict
    first_round: int
    last_round: int
    selections: int = 1
    companions: list = field(default_factory=list)


def _covers(outer, inner):
    return (outer["source_id"] == inner["source_id"] and outer["start_char"] <= inner["start_char"]
            and outer["end_char"] >= inner["end_char"])


class EvidenceMemory:
    """Keep validated nominations in a request-local ledger, expose bounded original excerpts."""

    def __init__(self, max_spans):
        self.max_spans = max_spans
        self.entries = {}

    def remember(self, proposed, view, registry, round_number):
        for citation in proposed:
            if not isinstance(citation, dict):
                continue
            evidence_id = citation.get("evidence_id")
            visible = view.visible.get(evidence_id)
            if visible is None or visible.citation() != citation:
                continue
            if evidence_id in self.entries:
                entry = self.entries[evidence_id]
                if entry.last_round != round_number:
                    entry.last_round = round_number
                    entry.selections += 1
                continue
            entry = MemoryEntry(visible.citation(), round_number, round_number)
            # A data row in a visible pipe table may need its model header in
            # later rounds. Derive only the original header of that same table.
            text = view.current.get(visible.source_id)
            if text is not None:
                headers = set()
                for (hstart, hend, _), (rstart, rend) in _table_headers(text):
                    if visible.start_char <= rstart and rend <= visible.end_char:
                        if visible.start_char <= hstart and hend <= visible.end_char:
                            continue
                        if (hstart, hend) in headers or hend - hstart > 600:
                            continue
                        headers.add((hstart, hend))
                        header = registry.add(visible.source_id, hstart, hend, text)
                        entry.companions.append(header.citation())
            self.entries[evidence_id] = entry

    def select(self, budget, previous, round_number):
        # Balance previously nominated evidence across the rounds in which it
        # was discovered. Within a round, prioritize repeated recent selections.
        # No gold labels, extra model inference, or raw unselected chunks are used.
        groups = defaultdict(list)
        for entry in self.entries.values():
            groups[entry.first_round].append(entry)
        ordered = [sorted(group, key=lambda item: (-item.selections, -item.last_round))
                   for _, group in sorted(groups.items())]
        selected, used, admitted = [], 0, set()
        while ordered and len(selected) < self.max_spans:
            for group in ordered:
                entry = group.pop(0)
                bundle = []
                for citation in [entry.citation, *entry.companions]:
                    if not any(_covers(item, citation) for item in selected + bundle):
                        bundle.append(citation)
                chars = sum(len(item["quote"]) for item in bundle)
                if len(selected) + len(bundle) <= self.max_spans and used + chars <= budget:
                    selected.extend(bundle)
                    used += chars
                    admitted.add(entry.citation["evidence_id"])
            ordered = [group for group in ordered if group]
        # A nomination may be covered by another selected original range.
        admitted.update(eid for eid, entry in self.entries.items() if any(_covers(item, entry.citation) for item in selected))
        previous_ids = {item["evidence_id"] for item in previous}
        restored = [eid for eid in admitted if eid not in previous_ids and self.entries[eid].first_round < round_number]
        return selected, {"ledger_spans": len(self.entries), "active_spans": len(selected), "active_chars": used,
                          "deferred_nominations": len(self.entries) - len(admitted), "restored_nominations": sorted(restored),
                          "table_context_spans": sum(item["evidence_id"] not in self.entries for item in selected)}
