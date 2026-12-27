"""BGE/HNSW and full-scope BM25 with RRF; no cross-encoder inference."""

import asyncio
import json
from collections import OrderedDict
from dataclasses import dataclass, field
from time import perf_counter

from src.ingestion.retrieval_context import CONTEXT_METADATA, retrieval_text
from src.retrieval.ranking import ScopedBM25, balanced_ranked_ids, reciprocal_rank_scores
from src.retrieval.text import industrial_tokens
from src.security.auth import canonical_filter


REQUEST_RETRIEVAL_VERSION = "scoped-request-index-vector-reuse-v1"


def _scope_key(principal, filters, epoch):
    return principal.scope, json.dumps(canonical_filter(filters), sort_keys=True), epoch


@dataclass
class RequestRetrievalContext:
    owner: object
    scope_key: tuple
    sparse_index: object = None
    vector_query: str | None = None
    vector: object = None
    searches: list = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    capture_rankings: bool = False

    def diagnostics(self):
        return {"searches": self.searches.copy(),
                "embedding_reuses": sum(s["embedding_reused"] for s in self.searches),
                "sparse_reuses": sum(s["bm25_reused"] for s in self.searches)}


class HybridRetriever:
    def __init__(self, vector_store, settings):
        self.vector_store, self.settings = vector_store, settings
        self._indexes = OrderedDict()
        self._lock = asyncio.Lock()
        self.sparse_cache_hits = 0
        self.sparse_cache_builds = 0
        self._source_catalogs = OrderedDict()
        self._source_lock = asyncio.Lock()
        self.source_catalog_hits = 0
        self.source_catalog_builds = 0

    async def _sparse_index(self, principal, filters, epoch):
        key = _scope_key(principal, filters, epoch)
        # A scope epoch comes from Redis's atomic lookup/mutation protocol. If it
        # is unavailable, build a fresh index; do not reuse possibly stale data.
        cacheable = bool(epoch and self.settings.bm25_cached_scopes)
        async with self._lock:
            if cacheable and key in self._indexes:
                self.sparse_cache_hits += 1
                self._indexes.move_to_end(key)
                return self._indexes[key]
            self.sparse_cache_builds += 1
            documents, offset = {}, 0
            while True:
                batch = await self.vector_store.get_documents(
                    principal=principal, filters=filters, limit=1000, offset=offset
                )
                if batch and all(doc["id"] in documents for doc in batch):
                    raise RuntimeError("Sparse corpus pagination did not advance")
                for doc in batch:
                    source = {**doc["metadata"], "id": doc["id"], "text": doc["text"], "retrieval_text": doc["text"]}
                    if self.settings.structured_context_mode != "none" and doc["metadata"].get(CONTEXT_METADATA):
                        source["retrieval_text"] = retrieval_text(doc["text"], json.loads(doc["metadata"][CONTEXT_METADATA]))
                    documents[doc["id"]] = source
                if len(batch) < 1000:
                    break
                offset += len(batch)
            index = await asyncio.to_thread(ScopedBM25, documents.values(), principal, industrial_tokens,
                                            stable_ties=self.settings.retrieval_tie_breaker == "stable")
            if cacheable:
                for obsolete in list(self._indexes):
                    if obsolete[0] == principal.scope and obsolete[2] != epoch:
                        del self._indexes[obsolete]
                self._indexes[key] = index
                while len(self._indexes) > self.settings.bm25_cached_scopes:
                    # A small source-specific index should not displace this
                    # user's much larger global index in a mixed workload.
                    global_key = (principal.scope, "null", epoch)
                    if self.settings.bm25_preserve_global_index and filters and global_key in self._indexes:
                        victim = next(item for item in self._indexes if item != global_key)
                        del self._indexes[victim]
                    else:
                        self._indexes.popitem(last=False)
            return index

    def create_request_context(self, *, principal, filters=None, epoch=None, capture_rankings=False):
        return RequestRetrievalContext(self, _scope_key(principal, filters, epoch), capture_rankings=capture_rankings)

    def _ordered_dense(self, dense, index):
        dense = [doc for doc in dense if doc["score"] >= self.settings.min_similarity]
        if index.stable_ties:
            # Resolve equal scores among returned candidates. HNSW itself may
            # still choose a different set at its top-k boundary.
            dense.sort(key=lambda doc: (-doc["score"], index.order_key(doc["id"], doc)))
        return dense

    @staticmethod
    def _route_diagnostics(backend_dense, dense, sparse_scored, scores):
        def scored_documents(documents):
            return [{"id": doc["id"], "score": doc["score"]} for doc in documents]

        return {"hnsw_backend": scored_documents(backend_dense), "hnsw": scored_documents(dense),
                "bm25": [{"id": cid, "score": score} for cid, score in sparse_scored],
                "rrf": [{"id": cid, "score": score} for cid, score in scores.items()]}

    async def search(self, query, depth, *, principal, filters=None, epoch=None, exclude=(), request_context=None):
        if request_context is None:
            return await self._search(query, depth, principal, filters, epoch, exclude, None)
        if request_context.owner is not self or request_context.scope_key != _scope_key(principal, filters, epoch):
            raise PermissionError("Retrieval context belongs to a different retriever, principal, scope or epoch")
        async with request_context.lock:
            return await self._search(query, depth, principal, filters, epoch, exclude, request_context)

    async def _search(self, query, depth, principal, filters, epoch, exclude, context):
        if context is None:
            index, dense = await asyncio.gather(
                self._sparse_index(principal, filters, epoch),
                self.vector_store.search(query, depth, filters, principal=principal),
            )
        else:
            timing = {"depth": depth, "bm25_reused": context.sparse_index is not None,
                      "embedding_reused": context.vector is not None and context.vector_query == query}

            async def sparse_index():
                started = perf_counter()
                if context.sparse_index is None:
                    context.sparse_index = await self._sparse_index(principal, filters, epoch)
                timing["bm25_index_ms"] = (perf_counter() - started) * 1000
                return context.sparse_index

            async def dense_search():
                started = perf_counter()
                if not timing["embedding_reused"]:
                    context.vector = await self.vector_store.embed_query(query)
                    context.vector_query = query
                timing["embedding_ms"] = (perf_counter() - started) * 1000
                started = perf_counter()
                docs = await self.vector_store.search(query, depth, filters, principal=principal, query_vector=context.vector)
                timing["dense_search_ms"] = (perf_counter() - started) * 1000
                return docs

            index, dense = await asyncio.gather(sparse_index(), dense_search())
            context.searches.append(timing)
        backend_dense = dense
        dense = self._ordered_dense(backend_dense, index)
        started = perf_counter()
        sparse_scored = await asyncio.to_thread(index.search_scored, query, depth)
        sparse_ids = [cid for cid, _ in sparse_scored]
        if context is not None:
            timing["bm25_search_ms"] = (perf_counter() - started) * 1000
        if not dense and not sparse_ids:
            if context is not None and context.capture_rankings:
                timing["rankings"] = self._route_diagnostics(backend_dense, dense, sparse_scored, {})
            return [], []
        started = perf_counter()
        sparse = await self.vector_store.get_documents(principal=principal, filters=filters, ids=sparse_ids)
        documents = {doc["id"]: doc for doc in [*sparse, *dense]}
        present = {doc["id"] for doc in sparse}
        scores = reciprocal_rank_scores(
            ([doc["id"] for doc in dense], [cid for cid in sparse_ids if cid in present]),
            self.settings.corrective_rrf_k,
            tie_key=lambda cid: index.order_key(cid, documents[cid]),
        )
        excluded = set(exclude)
        ranked = [{**documents[cid], "score": score} for cid, score in scores.items() if cid not in excluded]
        if context is not None:
            timing["fetch_fusion_ms"] = (perf_counter() - started) * 1000
            if context.capture_rankings:
                timing["rankings"] = self._route_diagnostics(backend_dense, dense, sparse_scored, scores)
        return ranked[:depth], list(scores)

    async def search_subqueries(self, queries, depth, limit, *, principal, filters=None, epoch=None,
                                exclude=(), request_context, workers=2):
        """Batch BGE inference, then bounded parallel scoped HNSW/BM25 searches."""
        if (request_context.owner is not self
                or request_context.scope_key != _scope_key(principal, filters, epoch)):
            raise PermissionError("Retrieval context belongs to a different retriever, principal, scope or epoch")
        if not queries or len(set(queries)) != len(queries) or not 1 <= workers <= 4 or limit < 1:
            raise ValueError("Invalid targeted retrieval arguments")
        async with request_context.lock:
            timing = {"mode": "targeted", "depth": depth, "query_count": len(queries),
                      "workers": workers, "embedding_reused": False,
                      "bm25_reused": request_context.sparse_index is not None}
            started = perf_counter()
            if request_context.sparse_index is None:
                request_context.sparse_index = await self._sparse_index(principal, filters, epoch)
            timing["bm25_index_ms"] = (perf_counter() - started) * 1000
            index = request_context.sparse_index
            started = perf_counter()
            vectors = await self.vector_store.embed_queries(queries)
            timing["batch_embedding_ms"] = (perf_counter() - started) * 1000
            timing["embedding_queries"] = len(queries)
            semaphore = asyncio.Semaphore(workers)

            async def one(query, vector):
                async with semaphore:
                    dense, sparse = await asyncio.gather(
                        self.vector_store.search(query, depth, filters, principal=principal, query_vector=vector),
                        asyncio.to_thread(index.search_scored, query, depth),
                    )
                    return dense, self._ordered_dense(dense, index), sparse

            started = perf_counter()
            routes = await asyncio.gather(*(one(query, vector) for query, vector in zip(queries, vectors, strict=True)))
            timing["parallel_search_ms"] = (perf_counter() - started) * 1000
            started = perf_counter()
            sparse_ids = list(dict.fromkeys(cid for _, _, scored in routes for cid, _ in scored))
            sparse = await self.vector_store.get_documents(principal=principal, filters=filters, ids=sparse_ids) if sparse_ids else []
            documents = {doc["id"]: doc for doc in sparse}
            present = set(documents)
            excluded = set(exclude)
            rankings, scores = [], {}
            route_diagnostics = []
            for backend_dense, dense, sparse_scored in routes:
                ids = [cid for cid, _ in sparse_scored]
                documents.update((doc["id"], doc) for doc in dense)
                fused = reciprocal_rank_scores(([doc["id"] for doc in dense], [cid for cid in ids if cid in present]),
                                               self.settings.corrective_rrf_k,
                                               tie_key=lambda cid: index.order_key(cid, documents[cid]))
                # Preserve each independent ranking before allocating the shared budget.
                rankings.append([cid for cid in fused if cid not in excluded][:depth])
                for cid, score in fused.items():
                    scores[cid] = max(scores.get(cid, 0), score)
                if request_context.capture_rankings:
                    route_diagnostics.append(self._route_diagnostics(backend_dense, dense, sparse_scored, fused))
            selected = balanced_ranked_ids(rankings, limit)
            timing["fetch_fusion_ms"] = (perf_counter() - started) * 1000
            timing["candidate_counts"] = [len(rank) for rank in rankings]
            timing["selected_ids"] = selected
            if request_context.capture_rankings:
                timing["route_rankings"] = route_diagnostics
            request_context.searches.append(timing)
            return [{**documents[cid], "score": scores[cid]} for cid in selected], list(scores)

    async def neighbor(self, anchor, direction, *, principal, filters=None):
        return await self.vector_store.neighbor(anchor, direction, principal=principal, filters=filters)

    async def find_source_documents(self, reference, *, principal, filters=None, epoch=None):
        # Arbitrary caller filters may refer to individual chunk metadata. Keep
        # their actual Chroma semantics. Without a trusted epoch, no catalog is reused.
        if filters or not epoch or not self.settings.source_catalog_cached_scopes:
            return await self.vector_store.find_source_documents(reference, principal=principal, filters=filters)
        key = (principal.scope, epoch)
        async with self._source_lock:
            if key in self._source_catalogs:
                self.source_catalog_hits += 1
                self._source_catalogs.move_to_end(key)
            else:
                self.source_catalog_builds += 1
                catalog = await self.vector_store.build_source_catalog(principal=principal)
                for obsolete in list(self._source_catalogs):
                    if obsolete[0] == principal.scope and obsolete != key:
                        del self._source_catalogs[obsolete]
                self._source_catalogs[key] = catalog
                while len(self._source_catalogs) > self.settings.source_catalog_cached_scopes:
                    self._source_catalogs.popitem(last=False)
            return self._source_catalogs[key].find(reference)
