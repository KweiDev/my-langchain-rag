"""Full-corpus BM25 and deterministic reciprocal rank fusion shared with evaluation."""

import hashlib
import json
import math
from collections import Counter, defaultdict

from src.retrieval.text import tokens

STABLE_RANKING_VERSION = "scoped-content-tie-order-v1"


def stable_chunk_key(metadata, text):
    """Stable tie priority for a logical chunk across independent uploads.

    Ownership, source identity, position and exact content distinguish chunks.
    Publication IDs and timestamps are intentionally excluded because they can
    change on re-ingestion. This key is used only for sorting, never access.
    """
    fields = ("tenant_id", "user_id", "document_number", "document_title", "source", "page", "chunk_index")
    values = [metadata.get(field) for field in fields]
    # Private documents ingested before visibility metadata was introduced.
    values.append(metadata.get("visibility") or "private")
    encoded = json.dumps([values, text], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class ScopedBM25:
    def __init__(self, documents, principal, tokenizer=tokens, *, stable_ties=False):
        self.tokenizer = tokenizer
        self.stable_ties = stable_ties
        self.order_keys = {}
        self.postings = defaultdict(list)
        lengths = {}
        for doc in documents:
            if not principal.can_read(doc):
                continue
            if stable_ties:
                self.order_keys[doc["id"]] = stable_chunk_key(doc, doc["text"])
            terms = Counter(self.tokenizer(doc.get("retrieval_text", doc["text"])))
            lengths[doc["id"]] = terms.total()
            for term, count in terms.items():
                self.postings[term].append((doc["id"], count))
        self.count = len(lengths)
        average = sum(lengths.values()) / max(self.count, 1) or 1
        self.length_penalty = {
            doc_id: 1.5 * (0.25 + 0.75 * length / average) for doc_id, length in lengths.items()
        }

    def order_key(self, doc_id, document=None):
        if not self.stable_ties:
            return (doc_id,)
        key = self.order_keys.get(doc_id)
        if key is None and document is not None:
            key = stable_chunk_key(document["metadata"], document["text"])
        # Truly identical logical duplicates retain distinct storage IDs.
        return (key or doc_id, doc_id)

    def search_scored(self, query, top_k):
        scores = defaultdict(float)
        for term in sorted(set(self.tokenizer(query))):
            posting = self.postings.get(term, ())
            idf = math.log1p((self.count - len(posting) + 0.5) / (len(posting) + 0.5))
            for doc_id, count in posting:
                scores[doc_id] += idf * count * 2.5 / (count + self.length_penalty[doc_id])
        ordered = sorted(scores, key=lambda doc_id: (-scores[doc_id], self.order_key(doc_id)))[:top_k]
        return [(doc_id, scores[doc_id]) for doc_id in ordered]

    def search(self, query, top_k):
        return [doc_id for doc_id, _ in self.search_scored(query, top_k)]


def reciprocal_rank_scores(rankings, k=60, *, tie_key=None):
    scores = defaultdict(float)
    best_ranks = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(dict.fromkeys(ranking), 1):
            scores[doc_id] += 1 / (k + rank)
            best_ranks[doc_id] = min(rank, best_ranks.get(doc_id, rank))
    ordered = sorted(scores, key=lambda doc_id: (-scores[doc_id], best_ranks[doc_id],
                                                 tie_key(doc_id) if tie_key else doc_id))
    return {doc_id: scores[doc_id] for doc_id in ordered}


def reciprocal_rank_fusion(rankings, k=60, *, tie_key=None):
    return list(reciprocal_rank_scores(rankings, k, tie_key=tie_key))


def balanced_ranked_ids(rankings, limit, exclude=()):
    """Interleave by rank, giving each target a slot before deeper results."""
    seen, result = set(exclude), []
    for depth in range(max(map(len, rankings), default=0)):
        for ranked in rankings:
            if depth < len(ranked) and ranked[depth] not in seen:
                seen.add(ranked[depth])
                result.append(ranked[depth])
                if len(result) >= limit:
                    return result
    return result
