"""One bounded, original-question-anchored follow-up search for corrective RAG."""

import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher

from src.retrieval.text import industrial_tokens


EXPANSION_VERSION = "constrained-grounded-expansion-v1"
_GENERIC = set("缺少 缺乏 不足 未见 未找到 未提供 证据 原文 文档 资料 信息 相关 内容 问题 回答 确认 明确 具体 条件 要求 是否 什么 哪些 哪个 需要 无法 现有 当前 提供 支持 数据 说明 情况 结果 依据 以上 以下 可以 应该 进行 以及 的值 当前证据 相关信息 具体信息 no not missing evidence information answer question details available relevant need the and for with from about what which unknown".split())


def _normalized(text):
    return unicodedata.normalize("NFKC", text).casefold()


def _substantive_tokens(text):
    return {word for word in industrial_tokens(text) if len(word) >= 2 and word not in _GENERIC}


def scope_fully_read(seen, allowed_documents):
    """Prove completeness only from consistent owned chunk positions."""
    if not allowed_documents:
        return False
    by_document = defaultdict(list)
    for doc in seen.values():
        metadata = doc["metadata"]
        by_document[metadata.get("document_id")].append(metadata)
    for identity in allowed_documents:
        records = by_document[identity]
        totals = {row.get("total_chunks") for row in records}
        if len(totals) != 1:
            return False
        total = next(iter(totals))
        if type(total) is not int or total <= 0 or len(records) < total:
            return False
        if {row.get("chunk_index") for row in records} != set(range(total)):
            return False
    return True


def grounded_terms(question, missing, retained):
    """Extract short literal phrases shared by the gap and validated excerpts."""
    original, gap = _normalized(question), _normalized(missing[:1000])
    candidates = set()
    for item in retained:
        quote = _normalized(item["quote"])
        for block in SequenceMatcher(None, gap, quote, autojunk=False).get_matching_blocks():
            for match in re.finditer(r"[\u3400-\u9fff]{3,12}|(?<![a-z0-9])[a-z]{3,20}(?![a-z0-9])", gap[block.a:block.a + block.size]):
                term = match.group()
                if term not in original and term not in _GENERIC and _substantive_tokens(term):
                    candidates.add(term)
    selected = []
    for term in sorted(candidates, key=lambda value: (-len(value), value)):
        if any(term in previous or previous in term for previous in selected):
            continue
        if sum(map(len, selected)) + len(term) > 32:
            continue
        selected.append(term)
        if len(selected) == 3:
            break
    return selected


def plan_expansion(question, status, missing, retained, seen, allowed_documents, mode):
    """Return a traceable query, or the exact reason to skip the extra search."""
    if status not in {"partial", "insufficient"}:
        return {"status": "skipped", "reason": "assessment_not_missing_evidence"}
    if scope_fully_read(seen, allowed_documents):
        return {"status": "skipped", "reason": "all_scoped_chunks_read"}
    missing = missing.strip()[:1000] if isinstance(missing, str) else ""
    # Require a specific original-question concept in the missing-information
    # diagnostic. Generic refusals alone do not justify another retrieval.
    overlap = _substantive_tokens(question) & _substantive_tokens(missing)
    if not missing or not overlap:
        return {"status": "skipped", "reason": "no_specific_question_gap"}
    terms = grounded_terms(question, missing, retained) if mode == "grounded" else []
    query = " ".join([question, *terms])
    return {"status": "planned", "reason": "ranked_and_adjacent_evidence_exhausted",
            "gap": missing, "query": query, "terms": terms, "mode": mode}
