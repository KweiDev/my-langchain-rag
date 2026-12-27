"""LangGraph corrective RAG with explicit scopes and versioned caching."""

import asyncio
from contextlib import nullcontext
import hashlib
import json
from copy import deepcopy
from time import perf_counter
from typing import Any, TypedDict

from src.agents.corrective import CorrectiveRAG
from src.generation.evidence import claim_citations
from src.ingestion.structured_document import STRUCTURE_REVISION, citation_locations
from src.ingestion.retrieval_context import CONTEXT_REVISION
from src.ingestion.structured_chunking import CHUNKING_REVISION
from src.retrieval.vector_store import VectorStoreManager
from src.retrieval.embeddings import BGE_REVISION
from src.retrieval.hybrid import HybridRetriever, REQUEST_RETRIEVAL_VERSION
from src.retrieval.ranking import STABLE_RANKING_VERSION
from src.retrieval.source_constraints import SOURCE_CONSTRAINT_VERSION
from src.generation.memory import ADAPTIVE_MEMORY_VERSION, EVIDENCE_MEMORY_VERSION
from src.generation.generator import CHAT_FORMAT_VALIDATION_VERSION, SPAN_RETENTION_OVERFLOW_VERSION
from src.retrieval.corrective_expansion import EXPANSION_VERSION
from src.retrieval.targeted_expansion import TARGETED_EXPANSION_VERSION
from src.security.auth import canonical_filter, validate_filters


class RAGState(TypedDict):
    query: str
    top_k: int
    filters: dict
    principal: Any
    retrieved_docs: list
    candidate_ids: list
    generated: dict
    stages: dict
    epoch: str | None


class RAGOrchestrator:
    def __init__(self, vector_store, cache, evaluator, generator, settings, graph=None):
        self.vector_store, self.cache, self.evaluator = vector_store, cache, evaluator
        self.generator, self.settings = generator, settings
        self.graph = graph
        self.corrective = CorrectiveRAG(HybridRetriever(vector_store, settings), generator, settings)
        self._inflight = {}
        self.fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "pipeline": "tenant-rag-v6-corrective",
                    **({"structured_ingestion": STRUCTURE_REVISION,
                        "structured_chunk_tokens": settings.bge_chunk_tokens,
                        "structured_chunk_overlap": settings.bge_chunk_overlap,
                        "structured_pdf_table_format": settings.structured_pdf_table_format}
                       if settings.ingestion_mode == "structured" else {}),
                    **({"structured_chunking": CHUNKING_REVISION} if settings.structured_chunk_mode == "layout" else {}),
                    **({"structured_context": CONTEXT_REVISION, "structured_context_mode": settings.structured_context_mode,
                        "structured_context_tokens": settings.structured_context_tokens} if settings.structured_context_mode != "none" else {}),
                    "prompt": generator.version,
                    "vector_backend": settings.vector_store_backend,
                    "embedding": settings.embedding_model,
                    "embedding_backend": settings.embedding_backend,
                    "embedding_revision": BGE_REVISION if settings.embedding_backend == "local_bge" else None,
                    "dimensions": settings.embedding_dimensions,
                    "generation": settings.generation_backend,
                    "generation_model": settings.generation_model,
                    **({"generation_api_format": settings.generation_api_format}
                       if settings.generation_api_format != "chat_completions" else {}),
                    **({"chat_format_validation": CHAT_FORMAT_VALIDATION_VERSION}
                       if settings.generation_backend == "openai" else {}),
                    "generation_base_url": settings.generation_base_url,
                    "knowledge_base": {
                        "chroma_host": settings.chroma_host,
                        "chroma_port": settings.chroma_port,
                        "chroma_path": settings.chroma_persist_dir
                        if not settings.chroma_host
                        else None,
                    },
                    "min_similarity": settings.min_similarity,
                    "context_chars": settings.max_context_chars,
                    "rag_mode": settings.rag_mode,
                    "corrective": {
                        "prompt": generator.corrective_version,
                        "evidence_mode": settings.corrective_evidence_mode,
                        "span_prompt": (generator.span_focused_version if settings.corrective_span_focus else generator.span_version)
                        if settings.corrective_evidence_mode == "span" else None,
                        **({"span_retention_overflow": SPAN_RETENTION_OVERFLOW_VERSION}
                           if settings.corrective_evidence_mode == "span" else {}),
                        "table_context": settings.corrective_table_context,
                        **({"evidence_memory": ADAPTIVE_MEMORY_VERSION if settings.corrective_memory_preserve_order else EVIDENCE_MEMORY_VERSION,
                            "memory_max_spans": settings.corrective_memory_max_spans}
                           if settings.corrective_evidence_memory else {}),
                        **({"source_constraint": SOURCE_CONSTRAINT_VERSION, "source_catalog_cached_scopes": settings.source_catalog_cached_scopes}
                           if settings.corrective_source_constraint else {}),
                        **({"bm25_preserve_global_index": True} if settings.bm25_preserve_global_index else {}),
                        **({"citation_repair": (generator.citation_repair_focused_version
                                               if settings.corrective_citation_repair_focus else generator.citation_repair_version)}
                           if settings.corrective_citation_repair else {}),
                        "initial_depth": settings.corrective_initial_depth,
                        "batch_size": settings.corrective_batch_size,
                        "rrf_k": settings.corrective_rrf_k,
                        **({"retrieval_tie_breaker": STABLE_RANKING_VERSION} if settings.retrieval_tie_breaker == "stable" else {}),
                        "neighbors": settings.corrective_neighbors,
                        "max_neighbors": settings.corrective_max_neighbors,
                        "expanded_depth": settings.corrective_expanded_depth,
                        "max_rewrites": settings.corrective_max_rewrites,
                        **({"constrained_reretrieval": EXPANSION_VERSION,
                            "reretrieve_max_chunks": settings.corrective_reretrieve_max_chunks,
                            "reretrieve_max_rounds": settings.corrective_reretrieve_max_rounds,
                            "reretrieve_query_mode": settings.corrective_reretrieve_query_mode}
                           if settings.corrective_constrained_reretrieve else {}),
                        **({"request_retrieval_reuse": REQUEST_RETRIEVAL_VERSION} if settings.corrective_reretrieve_reuse_request else {}),
                        **({"targeted_reretrieval": TARGETED_EXPANSION_VERSION,
                            "target_max_queries": settings.corrective_targeted_max_queries,
                            "target_route_depth": settings.corrective_targeted_route_depth,
                            "target_workers": settings.corrective_targeted_workers} if settings.corrective_targeted_reretrieve else {}),
                        "max_rounds": settings.corrective_max_rounds,
                    },
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def _build_graph(self):
        from langgraph.graph import END, StateGraph

        workflow = StateGraph(RAGState)
        workflow.add_node("corrective", self._corrective_response)
        workflow.set_entry_point("corrective")
        workflow.add_edge("corrective", END)
        return workflow.compile()

    async def _corrective_response(self, state):
        generated, docs, candidates, stages = await self.corrective.run(
            state["query"], top_k=state["top_k"], filters=state["filters"],
            principal=state["principal"], epoch=state["epoch"],
        )
        state.update(generated=generated, retrieved_docs=docs, candidate_ids=candidates, stages=stages)
        return state

    def _get_cache_key(self, query, top_k, filters, principal):
        # Preserve question semantics: no case folding or punctuation removal.
        data = {
            "query": query.strip(),
            "top_k": top_k,
            "filters": canonical_filter(filters or {}),
            "scope": principal.scope,
            "pipeline": self.fingerprint,
        }
        return hashlib.sha256(
            json.dumps(
                data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()

    async def _compute(self, query, top_k, filters, principal, key, epoch, use_cache):
        if self.graph is None:
            self.graph = self._build_graph()
        snapshot = self.vector_store.read_snapshot(principal) if isinstance(self.vector_store, VectorStoreManager) else nullcontext()
        async with snapshot:
            state = await self.graph.ainvoke(
                {
                    "query": query,
                    "top_k": top_k,
                    "filters": filters,
                    "principal": principal,
                    "retrieved_docs": [],
                    "candidate_ids": [],
                    "generated": {},
                    "stages": {},
                    "epoch": epoch,
                }
            )
        cacheable = state["generated"].pop("_cacheable", True)
        result = {
            **state["generated"],
            "cached": False,
            "coalesced": False,
            "retrieved_ids": [doc["id"] for doc in state["retrieved_docs"]],
            "candidate_ids": state["candidate_ids"],
            "evaluation_score": None,
            "stage_latency_ms": state["stages"],
        }
        if self.settings.ingestion_mode == "structured":
            sources = {doc["id"]: doc for doc in result.get("sources", [])}
            for claim in result.get("claims", []):
                for citation in claim_citations(claim):
                    source = sources.get(citation.get("source_id"))
                    if source:
                        locations = citation_locations(source["text"], source["metadata"], citation)
                        if locations:
                            citation["source_locations"] = locations
        # Retrieval/model failures propagate and are never cached as successful answers.
        if use_cache and cacheable:
            await self.cache.store(principal.scope, key, result, epoch, shared_scope=principal.public_scope)
        return result

    async def process_query(self, query, top_k=5, use_cache=True, filters=None, *, principal):
        if not query.strip() or not 1 <= top_k <= 50:
            raise ValueError("Require a nonempty query and 1 <= top_k <= 50")
        query = query.strip()
        filters = validate_filters(filters) if filters else None
        start = perf_counter()
        try:
            key = self._get_cache_key(query, top_k, filters, principal)
            lookup = await self.cache.lookup(principal.scope, key, shared_scope=principal.public_scope) if use_cache else None
            # A disabled or missed answer cache still needs a corpus version.
            version = lookup.epoch if lookup and lookup.epoch else await self.cache.read_version(
                principal.scope, shared_scope=principal.public_scope)
            if lookup and lookup.value is not None:
                result = deepcopy(lookup.value)
                result["cached"] = True
                result["coalesced"] = False
                result["stage_latency_ms"] = {}
                # Never trust an accidentally corrupted cache scope.
                if any(
                    not principal.can_read(doc.get("metadata", {})) for doc in result.get("sources", [])
                ):
                    raise PermissionError("Out-of-scope cached source")
                if self.settings.corrective_source_constraint:
                    scope = (result.get("correction_trace") or {}).get("source_constraint") or {}
                    allowed = set(scope.get("document_ids", []))
                    cited = {doc["metadata"].get("document_id") for doc in result.get("sources", [])}
                    if (scope.get("status") not in {"unrestricted", "matched"}
                            or scope.get("status") == "matched" and (not allowed or not cited or not cited <= allowed
                                or scope.get("requires_all") and cited != allowed)):
                        raise PermissionError("Invalid cached document source constraint")
            else:
                epoch = version if self.cache.enabled else None
                if use_cache and epoch is not None and self.settings.cache_singleflight:
                    flight_key = (principal.scope, key, epoch)
                    task = self._inflight.get(flight_key)
                    coalesced = task is not None
                    if task is None:
                        task = asyncio.create_task(
                            self._compute(query, top_k, filters, principal, key, epoch, use_cache)
                        )
                        self._inflight[flight_key] = task

                        def finished(done, flight_key=flight_key):
                            self._inflight.pop(flight_key, None)
                            if not done.cancelled():
                                done.exception()

                        task.add_done_callback(finished)
                    result = deepcopy(await asyncio.shield(task))
                    result["coalesced"] = coalesced
                else:
                    result = await self._compute(
                        query, top_k, filters, principal, key, epoch, use_cache
                    )
            await self.cache.verify_version(principal.scope, version, shared_scope=principal.public_scope)
            result["latency_ms"] = (perf_counter() - start) * 1000
            await self.evaluator.evaluate(
                query,
                result["answer"],
                result["sources"],
                result["latency_ms"],
                scope=principal.scope,
                cached=result["cached"],
                stages=result.get("stage_latency_ms"),
            )
            return result
        except Exception:
            self.evaluator.record_error(principal.scope)
            raise

    async def close(self):
        if self._inflight:
            await asyncio.gather(*list(self._inflight.values()), return_exceptions=True)
