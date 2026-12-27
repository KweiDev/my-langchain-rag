import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.agents.corrective import CorrectiveRAG
from src.generation.evidence import EvidenceRegistry
from src.generation.generator import GroundedGenerator
from src.generation.memory import EvidenceMemory
from tests.test_corrective import doc
from tests.test_evidence import span_assessment


@pytest.mark.parametrize("enabled,adaptive", [(False, False), (True, False), (True, True)])
async def test_cross_round_eviction_and_recovery(settings, alice, enabled, adaptive):
    settings.corrective_evidence_mode = "span"
    settings.corrective_evidence_memory = enabled
    settings.corrective_memory_preserve_order = adaptive
    settings.corrective_max_rounds = 3
    settings.corrective_max_rewrites = 0
    documents = [doc(str(i), f"Required fact number {i + 1}.", alice, i) for i in range(11)]
    retriever = SimpleNamespace(search=AsyncMock(return_value=(documents, [d["id"] for d in documents])), neighbor=AsyncMock())

    async def assess(query, batch, retained, **options):
        ids = [item["id"] for source in batch for item in source["spans"]]
        if len(batch) == 5:
            return span_assessment("partial", retained=ids)
        visible = [item["id"] for item in retained] + ids
        if len(visible) != 11:
            return span_assessment("partial", retained=ids)
        claims = [{"text": "Recorded required facts", "evidence_ids": visible[i:i + 4]} for i in range(0, len(visible), 4)]
        return span_assessment("sufficient", claims=claims)

    generator = SimpleNamespace(assess_spans=AsyncMock(side_effect=assess))
    result, read, _, stages = await CorrectiveRAG(retriever, generator, settings).run("List all required facts", principal=alice)
    rounds = result["correction_trace"]["rounds"]
    assert result["abstained"] is not enabled
    assert len(read) == 11 and result["correction_trace"]["llm_calls"] == 3
    assert len(rounds[1]["retained_after"]) == (10 if enabled else 8)
    if enabled:
        assert len(result["sources"]) == 11 and stages["evidence_memory_ms"] >= 0
        assert rounds[1]["evidence_memory"]["active_chars"] <= settings.max_context_chars // 3
        assert rounds[1]["evidence_memory"]["deferred_nominations"] == 0
    if adaptive:
        assert rounds[1]["evidence_memory"]["selection_policy"] == "balanced_memory"
    retriever.search.assert_awaited_once()


@pytest.mark.parametrize("enabled,adaptive", [(False, False), (True, False), (True, True)])
async def test_adaptive_memory_preserves_c3_order_for_equal_span_sets(settings, alice, enabled, adaptive):
    settings.corrective_evidence_mode = "span"
    settings.corrective_evidence_memory = enabled
    settings.corrective_memory_preserve_order = adaptive
    settings.corrective_max_rounds = 3
    settings.corrective_max_rewrites = 0
    documents = [doc(str(i), f"Independent fact {i + 1}.", alice, i) for i in range(11)]
    retriever = SimpleNamespace(search=AsyncMock(return_value=(documents, [d["id"] for d in documents])), neighbor=AsyncMock())
    generator = SimpleNamespace(assess_spans=AsyncMock(side_effect=[
        span_assessment("partial", retained=["E1", "E2"]),
        span_assessment("partial", retained=["E1", "E2", "E6", "E7"]),
        span_assessment("sufficient", claims=[{"text": "Fact one", "evidence_ids": ["E1"]}]),
    ]))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("Find the facts", principal=alice)
    baseline_order = ["E1", "E2", "E6", "E7"]
    expected = ["E1", "E6", "E2", "E7"] if enabled and not adaptive else baseline_order
    second = result["correction_trace"]["rounds"][1]
    assert [item["evidence_id"] for item in second["retained_after"]] == expected
    assert [item["id"] for item in generator.assess_spans.await_args_list[2].args[2]] == expected
    if adaptive:
        assert second["evidence_memory"]["selection_policy"] == "baseline_order"
        assert second["evidence_memory"]["order_change_avoided"] is True
    assert not result["abstained"]


@pytest.mark.parametrize("enabled", [False, True])
async def test_nomination_overflow_respects_local_memory_budget(settings, alice, enabled):
    settings.corrective_evidence_mode = "span"
    settings.corrective_evidence_memory = enabled
    settings.corrective_max_rounds = 3
    settings.corrective_max_rewrites = 0
    documents = [doc(str(i), f"Required fact number {i + 1}.", alice, i) for i in range(11)]
    retriever = SimpleNamespace(search=AsyncMock(return_value=(documents, [d["id"] for d in documents])), neighbor=AsyncMock())

    async def respond(**request):
        data = json.loads(request["messages"][1]["content"])
        ids = [item["id"] for source in data["new_documents"] for item in source["spans"]]
        ids += [item["id"] for item in data["retained_evidence"]]
        # The second batch nominates ten valid spans plus a fabricated ID.
        # Every final citation and retained span still requires visibility.
        claims = [{"text": "Required facts", "evidence_ids": ids[i:i + 4]} for i in range(0, len(ids), 4)] if len(ids) == 11 else []
        status = "sufficient" if claims else "partial"
        payload, _ = span_assessment(status, claims=claims, retained=[*ids, "E999"] if len(ids) >= 10 else ids)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(payload)))],
                               usage=SimpleNamespace(prompt_tokens=50, completion_tokens=20))

    create = AsyncMock(side_effect=respond)
    generator = GroundedGenerator(client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("List all required facts", principal=alice)
    trace = result["correction_trace"]
    second = trace["rounds"][1]
    assert create.await_count == 3 and trace["llm_calls"] == 3 and trace["format_retries"] == 0
    assert second["retention_overflows"] == [{"returned": 11, "requested_max": 8}]
    assert len(second["retained_after"]) == (10 if enabled else 8)
    assert all(item["evidence_id"] != "E999" for item in second["retained_after"])
    assert any(error["reason"] == "unknown_evidence_id" for error in second["citation_errors"])
    assert result["abstained"] is not enabled


def test_memory_only_admits_visible_ranges_and_balances_batches():
    registry = EvidenceRegistry()
    ledger = EvidenceMemory(2)
    previous = []
    for round_number in (1, 2):
        docs = [{"id": f"{round_number}-{i}", "text": f"fact {round_number}-{i}"} for i in range(2)]
        seen = {d["id"]: d for d in docs}
        view = registry.view(docs, [], seen)
        proposed = [span.citation() for span in view.visible.values()]
        forged = {**proposed[0], "quote": "invented"}
        ledger.remember([*proposed, forged], view, registry, round_number)
        previous, diagnostic = ledger.select(100, previous, round_number)
    assert {item["source_id"].split("-")[0] for item in previous} == {"1", "2"}
    assert diagnostic["ledger_spans"] == 4 and diagnostic["deferred_nominations"] == 2
    assert all(item["quote"] != "invented" for item in previous)
    assert ledger.select(1, previous, 3)[0] == []


def test_memory_table_header_survives_into_next_round():
    text = ("目录说明。" * 30 + "\n\n | 型号 | MS-9180B | MS-9200B |\n\n"
            " | 最大除湿量 | 180L/D | 200L/D |\n\n | 最大功率 | 4200W | 4200W |\n\n"
            " | 电源 | 380V-50Hz(220v50Hz)可选 | 380V-50Hz |\n\n")
    docs = {"one": {"id": "one", "text": text}}
    registry = EvidenceRegistry()
    view = registry.view([docs["one"]], [], docs)
    row = next(item.citation() for item in view.visible.values() if "| 电源 |" in item.quote)
    assert "| 型号 |" not in row["quote"]
    ledger = EvidenceMemory(16)
    ledger.remember([row], view, registry, 1)
    retained, info = ledger.select(4000, [], 1)
    assert info["table_context_spans"] == 1
    assert all(item["quote"] == text[item["start_char"]:item["end_char"]] for item in retained)
    next_view = registry.view([], retained, docs)
    assert any("MS-9180B" in item["text"] for item in next_view.retained)
    assert any("220v50Hz" in item["text"] for item in next_view.retained)
    # IDs kept only in the ledger cannot be fabricated in a response.
    empty_view = registry.view([], [], docs)
    raw, _ = span_assessment("sufficient", [{"text": "value", "evidence_ids": [row["evidence_id"]]}])
    assert empty_view.resolve(raw)["citation_errors"]
