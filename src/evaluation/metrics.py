"""Runtime diagnostics, explicitly distinct from labeled offline quality evaluation."""

import statistics
from collections import Counter, deque
from datetime import UTC, datetime

from src.retrieval.text import tokens


def percentile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    import math

    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


class EvaluationMetrics:
    def __init__(self, max_history=1000):
        self.max_history = max_history
        self._history = deque(maxlen=max_history)
        self._total_queries = 0
        self._total_errors = 0
        self._counts = Counter()

    async def evaluate(
        self, query, response, sources, latency_ms=None, *, scope="local", cached=False, stages=None
    ):
        # This overlap proxy cannot establish truth, entailment or answer correctness.
        answer_terms = set(tokens(response))
        context_terms = set(tokens(" ".join(source.get("text", "") for source in sources)))
        proxy = len(answer_terms & context_terms) / len(answer_terms) if answer_terms else 0.0
        self._history.append(
            {
                "query": query,
                "response_length": len(response),
                "num_sources": len(sources),
                "evidence_token_coverage": proxy,
                "latency_ms": latency_ms or 0,
                "scope": scope,
                "cached": cached,
                "stages": stages or {},
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )
        self._total_queries += 1
        self._counts[(scope, "queries")] += 1
        self._counts[(scope, "cache_hits")] += int(cached)
        return proxy

    def record_error(self, scope="local"):
        self._total_errors += 1
        self._counts[(scope, "errors")] += 1

    def get_summary(self, scope=None):
        recent = [item for item in self._history if scope is None or item["scope"] == scope]
        queries = self._total_queries if scope is None else self._counts[(scope, "queries")]
        errors = self._total_errors if scope is None else self._counts[(scope, "errors")]
        hits = (
            sum(count for (_, kind), count in self._counts.items() if kind == "cache_hits")
            if scope is None
            else self._counts[(scope, "cache_hits")]
        )
        latencies = [item["latency_ms"] for item in recent]
        return {
            "total_queries": queries,
            "total_errors": errors,
            "error_rate": errors / (queries + errors) if queries + errors else 0.0,
            "cache_hit_rate": hits / queries if queries else 0.0,
            "history_count": len(recent),
            "avg_evidence_token_coverage": statistics.mean(
                item["evidence_token_coverage"] for item in recent
            )
            if recent
            else 0.0,
            "avg_latency_ms": statistics.mean(latencies) if latencies else 0.0,
            "p50_latency_ms": percentile(latencies, 0.5),
            "p95_latency_ms": percentile(latencies, 0.95),
            "quality_note": "Token coverage is a diagnostic proxy, not factual correctness.",
        }

    def get_recent_queries(self, limit=10, scope="local"):
        return [dict(item) for item in reversed(self._history) if item["scope"] == scope][:limit]

    def reset(self):
        self._history.clear()
        self._counts.clear()
        self._total_queries = self._total_errors = 0
