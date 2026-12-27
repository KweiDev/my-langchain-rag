"""Bounded, conditional evidence reading shared by the API and its benchmark."""

import re
import unicodedata
from time import perf_counter

from src.generation.generator import ABSTENTION, GroundedGenerator, StructuredResponseError
from src.generation.evidence import EvidenceRegistry, attach_table_context, claim_citations
from src.generation.memory import EvidenceMemory
from src.retrieval.corrective_expansion import plan_expansion
from src.retrieval.embeddings import EmbeddingInputTooLong
from src.retrieval.source_constraints import resolve_source_scope
from src.retrieval.targeted_expansion import select_missing_subquestions


def _supported_quote(item, available):
    if not isinstance(item, dict):
        return False
    cid, quote = item.get("source_id"), item.get("quote")
    return (isinstance(cid, str) and isinstance(quote, str) and bool(quote.strip())
            and any(quote in text for text in available.get(cid, ())))


def _claim_supported(claim, available):
    if not isinstance(claim, dict):
        return False
    citations = claim_citations(claim)
    return bool(citations) and all(_supported_quote(citation, available) for citation in citations)


def _retain_baseline(proposed, retained, available, budget):
    """Retain recent nominations first within the evidence budget."""
    selected, unique = [], set()
    for item in [*proposed, *retained]:
        if not _supported_quote(item, available):
            continue
        cid, quote = item["source_id"], item["quote"]
        if len(quote) > 600 or len(quote) > budget or (cid, quote) in unique:
            continue
        selected.append({key: item[key] for key in ("source_id", "quote", "evidence_id", "start_char", "end_char") if key in item})
        unique.add((cid, quote))
        budget -= len(quote)
        if len(selected) == 8:
            break
    return selected


def _validate_assessment(payload, current, available, seen, table_context, required_documents=()):
    status = payload.get("status")
    if status not in {"sufficient", "partial", "insufficient", "conflict"}:
        raise ValueError("Invalid evidence assessment status")
    claims = payload.get("claims", [])
    additions = []
    if table_context and status == "sufficient" and isinstance(claims, list):
        enriched = []
        for claim in claims:
            updated, added = attach_table_context(claim, current)
            enriched.append(updated)
            additions.extend({key: item[key] for key in ("source_id", "start_char", "end_char")} for item in added)
        claims = enriched
    errors = list(payload.get("citation_errors", []))
    if status != "sufficient":
        return status, None, errors, additions
    for claim in claims if isinstance(claims, list) else []:
        if _claim_supported(claim, available):
            continue
        references = claim_citations(claim) if isinstance(claim, dict) else []
        references = references if isinstance(references, list) else []
        for citation in references:
            if _supported_quote(citation, available):
                continue
            cid = citation.get("source_id") if isinstance(citation, dict) else None
            quote = citation.get("quote") if isinstance(citation, dict) else None
            reason = ("source_not_visible" if not isinstance(cid, str) or cid not in available
                      else "empty_quote" if not isinstance(quote, str) or not quote.strip()
                      else "quote_not_exact")
            errors.append({"kind": "claim", "reason": reason, "source_id": cid})
        if not references:
            errors.append({"kind": "claim", "reason": "missing_citations"})
    if not claims:
        errors.append({"kind": "claim", "reason": "missing_claims"})
    if isinstance(claims, list) and claims and not any(error["kind"] == "claim" for error in errors):
        generated = GroundedGenerator.validate({"abstained": False, "claims": claims}, list(seen.values()))
        if not generated["abstained"]:
            if not set(required_documents) <= {doc["metadata"].get("document_id") for doc in generated["sources"]}:
                errors.append({"kind": "source", "reason": "required_source_missing"})
                return "partial", None, errors, additions
            return status, generated, errors, additions
        errors.append({"kind": "claim", "reason": "source_or_claim_validation_failed"})
    return "invalid_claims", None, errors, additions


def fill_query(original, rewrite):
    """Keep explicit standard/version and equipment identifiers in the new search."""
    if not rewrite.strip():
        return original
    pattern = (r"(?<![A-Za-z0-9])(?:GB(?:/[TZ])?|ISO|IEC|DIN|EN|ASTM|JB/T|HG/T)"
               r"\s*\d+(?:\.\d+)*(?:\s*[—–-]\s*\d{4})?"
               r"|(?<![A-Za-z0-9])[A-Za-z0-9]+(?:[-./_:][A-Za-z0-9]+)+")
    aliases = []
    normalized_rewrite = unicodedata.normalize("NFKC", rewrite).casefold()
    for match in re.finditer(pattern, original, flags=re.IGNORECASE):
        identifier = match.group()
        if not any(char.isdigit() for char in identifier) or not any(char.isascii() and char.isalpha() for char in identifier):
            continue
        if unicodedata.normalize("NFKC", identifier).casefold() not in normalized_rewrite:
            aliases.append(identifier)
    return " ".join([rewrite.strip(), *dict.fromkeys(aliases)])


class CorrectiveRAG:
    def __init__(self, retriever, generator, settings):
        self.retriever, self.generator, self.settings = retriever, generator, settings

    async def run(self, question, *, principal, filters=None, epoch=None, top_k=5):
        settings = self.settings
        batch_size = min(top_k, settings.corrective_batch_size)
        seen, candidates, retained, requested = {}, {}, [], set()
        pending, neighbor_queue = [], []
        rounds, searches = [], []
        registry = EvidenceRegistry() if settings.corrective_evidence_mode == "span" else None
        memory = EvidenceMemory(settings.corrective_memory_max_spans) if settings.corrective_evidence_memory else None
        rewrite_query = ""
        constrained = settings.corrective_constrained_reretrieve
        expansion = {"status": "not_triggered", "reason": "sufficient_initial_evidence"} if constrained else None
        last_status, last_missing = None, ""
        corrections = 0
        repair_attempted = False
        retrieval_ms = generation_ms = 0.0
        memory_ms = 0.0
        scope = None
        source_constraint_ms = 0.0
        if settings.corrective_source_constraint:
            start = perf_counter()
            scope = await resolve_source_scope(question, self.retriever, principal=principal, filters=filters, epoch=epoch)
            source_constraint_ms = (perf_counter() - start) * 1000
            retrieval_ms += source_constraint_ms
            if scope.status in {"not_found_or_inaccessible", "ambiguous"}:
                answer = ("指定文档匹配到多个可访问文件，请明确文件名称或版本。" if scope.status == "ambiguous"
                          else "当前授权资料库中未找到可验证的指定文件，无法依据该文件回答。")
                if not re.search(r"[\u3400-\u9fff]", question):
                    answer = ("The requested document is ambiguous; specify its identity or version." if scope.status == "ambiguous"
                              else "The requested document could not be verified in the authorized documents.")
                trace = {"termination": "source_" + scope.status, "source_constraint": scope.details(),
                         "rounds": [], "searches": [], "llm_calls": 0, "read_rounds": 0,
                         "format_retries": 0, "corrections": 0, "input_tokens": 0, "output_tokens": 0}
                if constrained:
                    trace["constrained_reretrieval"] = {"status": "skipped", "reason": "source_" + scope.status}
                result = {"answer": answer, "claims": [], "sources": [], "abstained": True,
                          "_cacheable": False, "correction_trace": trace}
                return result, [], [], {"retrieval_ms": retrieval_ms, "generation_ms": 0.0,
                                        "source_constraint_ms": source_constraint_ms}
            filters = scope.filters
        allowed_documents = frozenset(scope.document_ids) if scope is not None and scope.status == "matched" else frozenset()
        required_documents = allowed_documents if scope is not None and scope.requires_all else frozenset()
        request_context = self.retriever.create_request_context(principal=principal, filters=filters, epoch=epoch) if settings.corrective_reretrieve_reuse_request else None

        def verify_scope(documents):
            for doc in documents:
                metadata = doc.get("metadata", {})
                if not principal.can_read(metadata) or (allowed_documents and not scope.permits(metadata)):
                    raise PermissionError("Out-of-scope corrective evidence")

        async def search(query, depth, limit=None, subqueries=None):
            nonlocal pending, retrieval_ms
            start = perf_counter()
            options = {"request_context": request_context} if request_context is not None else {}
            if subqueries:
                docs, ids = await self.retriever.search_subqueries(
                    subqueries, depth, limit, principal=principal, filters=filters, epoch=epoch,
                    exclude=frozenset(seen), workers=settings.corrective_targeted_workers, **options)
            else:
                docs, ids = await self.retriever.search(query, depth, principal=principal, filters=filters, epoch=epoch,
                                                        exclude=frozenset(seen), **options)
            verify_scope(docs)
            candidates.update(dict.fromkeys(ids))
            pending = list({doc["id"]: doc for doc in docs if doc["id"] not in seen}.values())
            if limit is not None:
                pending = pending[:limit]
            elapsed = (perf_counter() - start) * 1000
            retrieval_ms += elapsed
            searches.append({"query": query, "depth": depth, "ids": [doc["id"] for doc in pending],
                             "latency_ms": elapsed, **({"subqueries": subqueries} if subqueries else {})})

        await search(question, settings.corrective_initial_depth)
        result = {"answer": ABSTENTION, "claims": [], "sources": [], "abstained": True, "_cacheable": False}
        reason = "round_limit"
        for _ in range(settings.corrective_max_rounds):
            if constrained and corrections and len(rounds) - expansion["round_before"] >= settings.corrective_reretrieve_max_rounds:
                reason = "reretrieval_round_limit"
                break
            neighbor_queue = [doc for doc in neighbor_queue if doc["id"] not in seen]
            pending = [doc for doc in pending if doc["id"] not in seen]
            if not pending and not neighbor_queue:
                if corrections >= settings.corrective_max_rewrites:
                    reason = "candidates_exhausted"
                    break
                subqueries = []
                if constrained:
                    expansion = plan_expansion(question, last_status, last_missing, retained, seen,
                                               allowed_documents, settings.corrective_reretrieve_query_mode)
                    if expansion["status"] != "planned":
                        reason = "candidates_exhausted"
                        break
                    corrected_query = expansion["query"]
                    expansion.update(read_before=len(seen), round_before=len(rounds),
                                     max_new_chunks=settings.corrective_reretrieve_max_chunks, max_new_rounds=settings.corrective_reretrieve_max_rounds)
                    if settings.corrective_targeted_reretrieve:
                        selection = select_missing_subquestions(question, expansion["gap"],
                            min(settings.corrective_targeted_max_queries, settings.corrective_reretrieve_max_chunks))
                        subqueries = list(dict.fromkeys(target["query"] for target in selection["targets"]))
                        expansion["target_selection"] = selection
                        if subqueries:
                            expansion.update(mode="targeted", target_queries=subqueries,
                                             target_route_depth=settings.corrective_targeted_route_depth,
                                             target_workers=settings.corrective_targeted_workers)
                else:
                    # The existing unconstrained benchmark mode may use an LLM rewrite.
                    corrected_query = fill_query(question, rewrite_query)
                corrections += 1
                limit = settings.corrective_reretrieve_max_chunks if constrained else None
                try:
                    await search(corrected_query, settings.corrective_targeted_route_depth if subqueries else settings.corrective_expanded_depth,
                                 limit, subqueries=subqueries)
                except EmbeddingInputTooLong:
                    if corrected_query == question and not subqueries:
                        raise
                    await search(question, settings.corrective_expanded_depth, limit)
                    if constrained:
                        expansion.update(query=question, terms=[], mode="original", fallback="embedding_length")
                        if subqueries:
                            expansion["target_queries"] = []
                if constrained:
                    expansion.update(status="searched", candidate_ids=[doc["id"] for doc in pending],
                                     retrieval_ms=searches[-1]["latency_ms"])
                rewrite_query = ""
                if not pending:
                    reason = "candidates_exhausted"
                    break

            # A suggested neighbor gets at most one slot alongside the ranked
            # candidates when available, avoiding an extra dedicated model call.
            if neighbor_queue:
                first = neighbor_queue.pop(0)
                pending = [first] + [doc for doc in pending if doc["id"] != first["id"]]
            batch = []
            remaining = settings.max_context_chars - sum(len(item["quote"]) for item in retained)
            while pending and len(batch) < batch_size:
                doc = pending[0]
                if doc["id"] in seen:
                    pending.pop(0)
                    continue
                if len(doc["text"]) > remaining:
                    if batch:
                        break
                    # Give new evidence priority over old excerpts when necessary.
                    while retained and len(doc["text"]) > remaining:
                        remaining += len(retained.pop()["quote"])
                    if len(doc["text"]) > remaining:
                        raise ValueError("A document chunk exceeds MAX_CONTEXT_CHARS; increase the context budget or rechunk")
                pending.pop(0)
                batch.append(doc)
                remaining -= len(doc["text"])
            if not batch:
                continue

            current = {doc["id"]: doc for doc in batch}
            available = {cid: [doc["text"]] for cid, doc in current.items()}
            for evidence in retained:
                available.setdefault(evidence["source_id"], []).append(evidence["quote"])
            retained_before = list(retained)
            seen.update(current)
            can_rewrite = (not constrained and not pending and not neighbor_queue and corrections < settings.corrective_max_rewrites)
            can_read_more = len(rounds) + 1 < settings.corrective_max_rounds
            start = perf_counter()
            location_keys = ("document_id", "chunk_index", "total_chunks", "source", "page")
            if allowed_documents:
                location_keys += ("document_number", "document_title", "document_version")
            documents = [{"id": doc["id"], "text": doc["text"],
                          "location": {key: doc["metadata"][key] for key in location_keys
                                       if key in doc["metadata"]}} for doc in batch]
            can_request_neighbor = (settings.corrective_neighbors and can_read_more
                                    and len(requested) < settings.corrective_max_neighbors
                                    and (not constrained or corrections == 0))
            try:
                options = {"allow_neighbors": can_request_neighbor, "allow_rewrite": can_rewrite and can_read_more}
                if registry is not None:
                    view = registry.view(documents, retained, seen)
                    raw, usage = await self.generator.assess_spans(question, view.documents, view.retained,
                                                                  focus=settings.corrective_span_focus, **options)
                    payload = view.resolve(raw)
                else:
                    payload, usage = await self.generator.assess(question, documents, retained, **options)
            except StructuredResponseError as exc:
                exc.query_progress = {
                    "completed_read_rounds": len(rounds), "failed_batch_ids": list(current),
                    "api_calls": sum(row["api_calls"] for row in rounds) + len(exc.diagnostics),
                    **{key: (sum(row[key] for row in rounds) + exc.usage[key]
                             if exc.usage[key] is not None and all(row[key] is not None for row in rounds) else None)
                       for key in ("input_tokens", "output_tokens")},
                }
                raise
            elapsed = (perf_counter() - start) * 1000
            generation_ms += elapsed
            status, generated, citation_errors, table_context_additions = _validate_assessment(
                payload, current, available, seen, settings.corrective_table_context, required_documents)
            api_calls = 1 + usage.get("format_retries", 0)
            repair_info = None
            if (registry is not None and settings.corrective_citation_repair and not repair_attempted
                    and status == "invalid_claims"):
                repair_attempted = True
                start = perf_counter()
                initial_errors = [error for error in citation_errors if error["kind"] == "claim"]
                try:
                    repaired_raw, repair_usage = await self.generator.assess_spans(
                        question, view.documents, view.retained, focus=settings.corrective_span_focus, **options,
                        citation_repair={"rejected_claims": raw["claims"], "errors": initial_errors},
                        repair_focus=settings.corrective_citation_repair_focus)
                except StructuredResponseError as exc:
                    repair_status, repair_errors = "format_error", []
                    repair_calls = len(exc.diagnostics)
                    repair_usage = {**exc.usage, "format_retries": repair_calls - 1, "format_errors": exc.diagnostics}
                else:
                    repaired = view.resolve(repaired_raw)
                    repair_status, repaired_result, repair_errors, repair_additions = _validate_assessment(
                        repaired, current, available, seen, settings.corrective_table_context, required_documents)
                    repair_calls = 1 + repair_usage.get("format_retries", 0)
                    if repaired_result is not None:
                        payload, status, generated = repaired, repair_status, repaired_result
                        citation_errors, table_context_additions = repair_errors, repair_additions
                # Only a fully validated repair replaces the original assessment.
                # Otherwise retain the original valid excerpts and continuation hints.
                repair_ms = (perf_counter() - start) * 1000
                repair_info = {"status": repair_status, "accepted": generated is not None,
                               "initial_errors": initial_errors, "citation_errors": repair_errors,
                               "api_calls": repair_calls, "llm_ms": repair_ms, **repair_usage}
                usage = {key: (usage[key] + repair_usage[key]
                               if usage.get(key) is not None and repair_usage.get(key) is not None else None)
                         for key in ("input_tokens", "output_tokens")} | {
                    "format_retries": usage.get("format_retries", 0) + repair_usage.get("format_retries", 0),
                    "format_errors": [*usage.get("format_errors", []), *repair_usage.get("format_errors", [])],
                    "retention_overflows": [*usage.get("retention_overflows", []), *repair_usage.get("retention_overflows", [])],
                }
                api_calls += repair_calls
                elapsed += repair_ms
                generation_ms += repair_ms
            if generated is not None:
                verify_scope(generated["sources"])
                result, reason = generated, "sufficient"

            # Store only verbatim excerpts that the LLM has actually seen, never
            # its unverified paraphrases or the whole prior context.
            proposed = payload.get("evidence", [])
            if not isinstance(proposed, list):
                raise ValueError("Invalid evidence retention payload")
            for item in proposed:
                if not _supported_quote(item, available):
                    citation_errors.append({"kind": "retention", "reason": "quote_not_visible"})
            memory_info = None
            if memory is not None:
                started = perf_counter()
                memory.remember(proposed, view, registry, len(rounds) + 1)
                selected, memory_info = memory.select(settings.max_context_chars // 3, retained, len(rounds) + 1)
                if settings.corrective_memory_preserve_order:
                    baseline = _retain_baseline(proposed, retained, available, settings.max_context_chars // 3)
                    # Stable IDs identify exact original ranges. Preserve the
                    # prompt order only if the two selections are precisely equal.
                    same_evidence = {item["evidence_id"]: item for item in baseline} == {item["evidence_id"]: item for item in selected}
                    memory_info["selection_policy"] = "baseline_order" if same_evidence else "balanced_memory"
                    memory_info["order_change_avoided"] = same_evidence and baseline != selected
                    if same_evidence:
                        selected = baseline
                retained = selected
                memory_info["processing_ms"] = (perf_counter() - started) * 1000
                memory_ms += memory_info["processing_ms"]
            else:
                retained = _retain_baseline(proposed, retained, available, settings.max_context_chars // 3)
            info = {"batch_ids": list(current), "retained_before": retained_before,
                    "retained_after": list(retained), "status": status, "llm_ms": elapsed,
                    "api_calls": api_calls,
                    "format_retries": usage.get("format_retries", 0),
                    "format_errors": usage.get("format_errors", []),
                    "citation_errors": citation_errors,
                    "table_context_additions": table_context_additions,
                    "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                    "missing_information": str(payload.get("missing_information", ""))[:1000],
                    "neighbor_ids": []}
            if repair_info is not None:
                info["citation_repair"] = repair_info
            if usage.get("retention_overflows"):
                info["retention_overflows"] = usage["retention_overflows"]
            if memory_info is not None:
                info["evidence_memory"] = memory_info
            rounds.append(info)
            last_status, last_missing = status, info["missing_information"]
            if reason == "sufficient":
                break
            if can_rewrite and isinstance(payload.get("rewrite_query"), str):
                rewrite_query = payload["rewrite_query"].strip()[:1000] or rewrite_query

            # Only a current scoped document with an exact visible boundary can
            # trigger a one-step neighbor request. The model never supplies IDs
            # for unknown chunks or bypasses the user's retrieval filters.
            if can_request_neighbor:
                hints = payload.get("neighbors", [])
                if not isinstance(hints, list):
                    raise ValueError("Invalid neighboring chunk request")
                for hint in hints[:2]:
                    if len(requested) >= settings.corrective_max_neighbors:
                        break
                    if not isinstance(hint, dict):
                        continue
                    anchor = current.get(hint.get("source_id"))
                    direction = {"previous": -1, "next": 1}.get(hint.get("direction"))
                    quote = hint.get("boundary_quote")
                    if not anchor or not direction or not isinstance(quote, str) or not quote.strip() or len(quote) > 160:
                        continue
                    boundary = anchor["text"][:200] if direction == -1 else anchor["text"][-200:]
                    key = (anchor["id"], direction)
                    if quote not in boundary or key in requested:
                        continue
                    requested.add(key)
                    start = perf_counter()
                    neighbor = await self.retriever.neighbor(anchor, direction, principal=principal, filters=filters)
                    retrieval_ms += (perf_counter() - start) * 1000
                    if neighbor is not None:
                        verify_scope([neighbor])
                        cid = neighbor["id"]
                        if cid not in seen and cid not in {doc["id"] for doc in neighbor_queue}:
                            neighbor_queue.append(neighbor)
                            candidates[cid] = None
                            info["neighbor_ids"].append(cid)

        trace = {"termination": reason, "rounds": rounds, "searches": searches,
                 "llm_calls": sum(row["api_calls"] for row in rounds), "read_rounds": len(rounds),
                 "format_retries": sum(row["format_retries"] for row in rounds), "corrections": corrections,
                 "input_tokens": sum(r["input_tokens"] for r in rounds) if all(r["input_tokens"] is not None for r in rounds) else None,
                 "output_tokens": sum(r["output_tokens"] for r in rounds) if all(r["output_tokens"] is not None for r in rounds) else None}
        result["correction_trace"] = trace
        if request_context is not None:
            trace["request_retrieval_reuse"] = request_context.diagnostics()
        stages = {"retrieval_ms": retrieval_ms, "generation_ms": generation_ms}
        if constrained:
            if expansion["status"] == "searched":
                expansion.update(read_after=len(seen) - expansion["read_before"],
                                 rounds_after=len(rounds) - expansion["round_before"], recovered=not result["abstained"])
            elif result["abstained"] and expansion["status"] == "not_triggered":
                expansion.update(status="skipped", reason=reason)
            trace["constrained_reretrieval"] = expansion
        if memory is not None:
            stages["evidence_memory_ms"] = memory_ms
        if scope is not None:
            trace["source_constraint"] = scope.details()
            stages["source_constraint_ms"] = source_constraint_ms
        return result, list(seen.values()), list(candidates), stages
