"""Select unresolved independent subquestions without another model call."""

import re
import unicodedata
from collections import Counter

from src.retrieval.corrective_expansion import _substantive_tokens


TARGETED_EXPANSION_VERSION = "missing-subquestion-balanced-rrf-v1"
_NUMBER = re.compile(r"(?:^|\n|(?<=[。！？?：:；;]))[ \t]*(?:[（(](\d{1,2})[）)]|(\d{1,2})[.、)）])[ \t]*")
_MISSING = re.compile(r"缺少|缺乏|缺失|证据不足|不足以|无证据|未(?:能|见|找到|提供|出现|给出|明确|说明|标明|检出|覆盖|包含|确认|完整)|无法|不能|需(?:要)?核实|尚未|不明确|待确认|missing|insufficient|not found", re.I)
_SUPPORTED = re.compile(r"已(?:有|具备|覆盖|得到|明确|确认|.*?支持)|有证据支持|可回答|证据充分|already supported", re.I)
_ITEM = re.compile(r"第\s*(\d{1,2}(?:\s*[、,，及和与]\s*\d{1,2})*)\s*(?:项|问|题)")
_DEPENDENT = re.compile(r"^(?:那么|因此|上述|以上|前者|后者|它|其(?:中|余|他)?|该(?:值|参数|设备|方法|材料|结果)|这种|此(?:时|值|结果|设备))|(?:上一|前一|前述|上述)(?:项|问|题|结果)")
_BOILERPLATE = re.compile(r"^(?:仅(?:依据|根据)(?:《[^》]+》\s*(?:和|、|及|与)?\s*)+)?(?:请)?(?:分别|逐项)?回答(?:以下|下列)?(?:工业技术)?(?:核查事项|问题|事项)[。：:\s]*$")
_QUESTION = re.compile(r"[?？]$")


def split_independent_questions(question):
    """Return original-text targets, conservatively retaining shared context.

    Numbered entries remain whole (including internal multiple question marks).
    A plain multi-sentence query is split only if every sentence independently
    asks a question. Unclear dependent references retain the original query.
    """
    matches = list(_NUMBER.finditer(question))
    prefix = ""
    if matches:
        if len(matches) < 2 or [int(m.group(1) or m.group(2)) for m in matches] != list(range(1, len(matches) + 1)):
            return []
        prefix = question[:matches[0].start()].strip()
        parts = [question[m.end():matches[i + 1].start() if i + 1 < len(matches) else len(question)].strip()
                 for i, m in enumerate(matches)]
        if _BOILERPLATE.fullmatch(prefix):
            prefix = ""
        # A trailing separate instruction may impose an additional requirement.
        if any(re.search(r"[?？]\s*\n\s*(?:另|还|并)须", part) for part in parts):
            return []
    else:
        parts = [part.strip() for part in re.findall(r"[^?？]+[?？]|[^?？]+$", question) if part.strip()]
        if len(parts) < 2 or any(not _QUESTION.search(part) for part in parts):
            return []
    if any(len(_substantive_tokens(part)) < 2 or _DEPENDENT.search(part) for part in parts):
        return []
    return [{"index": i + 1, "text": part, "query": f"{prefix}\n{part}" if prefix else part}
            for i, part in enumerate(parts)]


def select_missing_subquestions(question, gap, max_queries):
    parts = split_independent_questions(question)
    if not parts:
        return {"reason": "no_independent_subquestions", "subquestion_count": 0, "targets": []}
    terms = [_substantive_tokens(part["text"]) for part in parts]
    frequency = Counter(token for group in terms for token in group)
    scores, supported = {}, set()
    normalized = unicodedata.normalize("NFKC", gap)
    clauses = [clause.strip() for clause in re.split(r"[;；。\n]+|[,，](?=\s*(?:但|然而|而)?\s*第\s*\d)", normalized) if clause.strip()]
    # A leading missing-information statement can introduce subsequent list
    # entries. Positive-only clauses explicitly cancel this inheritance.
    missing_context = False
    for clause in clauses:
        # Separate explicit item statements even if joined by punctuation.
        negative, positive = bool(_MISSING.search(clause)), bool(_SUPPORTED.search(clause))
        references = {int(n) for match in _ITEM.finditer(clause) for n in re.findall(r"\d+", match.group(1))}
        references = {n for n in references if 1 <= n <= len(parts)}
        if positive and not negative:
            supported.update(references)
            missing_context = False
            continue
        if not negative and not missing_context:
            continue
        missing_context = negative or missing_context
        if references and not positive:
            for index in references:
                scores[index] = max(scores.get(index, 0), 100)
            continue
        # Match diagnostics against original literal concepts. Shared terms
        # such as CPU should carry less weight than a distinguishing model ID.
        clause_terms = _substantive_tokens(clause)
        for i, group in enumerate(terms, 1):
            distinctive = {token for token in group & clause_terms if frequency[token] == 1}
            strong = any(re.fullmatch(r"[a-z0-9][a-z0-9_./:-]{2,}", token) and
                         (any(c.isdigit() for c in token) or len(token) >= 4) for token in distinctive)
            if len(distinctive) >= 2 or strong:
                # Normalize for question length so short model/parameter
                # questions are not crowded out by verbose checklists.
                weight = sum(1 / frequency[t] for t in group)
                coverage = sum(1 / frequency[t] for t in group & clause_terms) / weight
                score = min(99, 70 * coverage + 3 * min(5, len(distinctive)) + 10 * strong)
                scores[i] = max(scores.get(i, 0), score)
    # Explicit positive-only diagnostics must not consume the follow-up budget.
    ranked = sorted((i for i in scores if i not in supported), key=lambda i: (-scores[i], i))
    targets = [{**parts[i - 1], "score": scores[i]} for i in ranked[:max_queries]]
    return {"reason": "specific_missing_subquestions" if targets else "uncertain_gap_mapping",
            "subquestion_count": len(parts), "targets": targets, "omitted_indices": ranked[max_queries:]}
