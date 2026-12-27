from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.agents.corrective import CorrectiveRAG
from src.generation.evidence import EvidenceRegistry, attach_table_context, spans
from src.generation.generator import GroundedGenerator, StructuredResponseError
from tests.test_corrective import doc


def test_spans_preserve_layout_and_numbers():
    text = '标题\r\n规格｜扭矩｜预紧力\nM8 | 27,3 | 18,1\n如要保留 IP 地址，请选中“保留 IP 地址”\n(Keep IP address) 复选框。'
    pieces = [text[start:end] for start, end in spans(text)]
    assert "".join(pieces) == text
    assert all(len(piece) <= 360 for piece in pieces)


def test_resolve_only_visible_ids_and_keep_exact_offsets():
    text = "控制器手册\n如要保留 IP 地址，请选中“保留 IP 地址”\n(Keep IP address) 复选框。"
    docs = {"one": {"id": "one", "text": text}, "two": {"id": "two", "text": "第二份独立资料。"}}
    registry = EvidenceRegistry()
    view = registry.view([docs["one"], docs["two"]], [], docs)
    first_id, second_id = list(view.visible)
    raw = {"status": "sufficient", "claims": [{"text": "正确选项", "evidence_ids": [first_id, second_id]}],
           "evidence_ids": [first_id], "neighbors": [], "missing_information": "", "rewrite_query": ""}
    result = view.resolve(raw)
    claim = result["claims"][0]
    assert {citation["source_id"] for citation in claim["citations"]} == {"one", "two"}
    for citation in claim["citations"]:
        source = docs[citation["source_id"]]["text"]
        assert source[citation["start_char"]:citation["end_char"]] == citation["quote"]
    validated = GroundedGenerator.validate({"abstained": False, "claims": [claim]}, list(docs.values()))
    assert not validated["abstained"] and len(validated["sources"]) == 2
    next_view = registry.view([], result["evidence"], docs)
    assert set(next_view.visible) == {first_id}
    rejected = next_view.resolve(raw)
    assert any(error["kind"] == "claim" and error["reason"] == "unknown_evidence_id" for error in rejected["citation_errors"])


def test_evidence_id_preserves_original_quote_linebreaks():
    text = "如要保留 IP 地址，请选中“保留 IP 地址”\n(Keep IP address) 复选框。"
    source = {"id": "one", "text": text}
    copied = text.replace("\n", " ")
    baseline = GroundedGenerator.validate({"abstained": False,
        "claims": [{"text": "保留 IP 地址", "source_id": "one", "quote": copied}]}, [source])
    registry = EvidenceRegistry()
    view = registry.view([source], [], {"one": source})
    resolved = view.resolve({"status": "sufficient", "claims": [{"text": "保留 IP 地址", "evidence_ids": ["E1"]}],
                             "evidence_ids": [], "neighbors": [], "missing_information": "", "rewrite_query": ""})
    candidate = GroundedGenerator.validate({"abstained": False, "claims": resolved["claims"]}, [source])
    assert baseline["abstained"] and not candidate["abstained"]
    assert candidate["claims"][0]["quote"] == text


async def test_span_id_can_answer_pdf_with_linebreak_without_copying_quote(settings, alice):
    settings.corrective_evidence_mode = "span"
    settings.corrective_max_rounds = 1
    settings.corrective_max_rewrites = 0
    text = "如要保留 IP 地址，请选中“保留 IP 地址”\n(Keep IP address) 复选框。"
    source = doc("one", text, alice)
    retriever = SimpleNamespace(search=AsyncMock(return_value=([source], ["one"])), neighbor=AsyncMock())
    generator = SimpleNamespace(assess_spans=AsyncMock(return_value=(
        {"status": "sufficient", "claims": [{"text": "勾选保留 IP 地址。", "evidence_ids": ["E1"]}],
         "evidence_ids": [], "neighbors": [], "missing_information": "", "rewrite_query": ""},
        {"input_tokens": 80, "output_tokens": 10},
    )))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("应勾选哪项？", principal=alice)
    assert not result["abstained"] and result["claims"][0]["quote"] == text
    assert result["correction_trace"]["read_rounds"] == 1
    assert result["correction_trace"]["llm_calls"] == 1


async def test_unknown_span_id_is_rejected_by_engine(settings, alice):
    settings.corrective_evidence_mode = "span"
    settings.corrective_max_rounds = 1
    settings.corrective_max_rewrites = 0
    source = doc("one", "authorized source text", alice)
    retriever = SimpleNamespace(search=AsyncMock(return_value=([source], ["one"])), neighbor=AsyncMock())
    generator = SimpleNamespace(assess_spans=AsyncMock(return_value=(
        {"status": "sufficient", "claims": [{"text": "unsupported", "evidence_ids": ["E99"]}],
         "evidence_ids": [], "neighbors": [], "missing_information": "", "rewrite_query": ""},
        {"input_tokens": 10, "output_tokens": 10},
    )))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("question", principal=alice)
    assert result["abstained"] and result["_cacheable"] is False
    assert result["correction_trace"]["rounds"][0]["status"] == "invalid_claims"


async def test_focused_prompt_only_changes_instruction():
    generator = GroundedGenerator()
    payload = {"status": "sufficient", "claims": [{"text": "42", "evidence_ids": ["E1"]}],
               "evidence_ids": [], "neighbors": [], "missing_information": "", "rewrite_query": ""}
    generator._request = AsyncMock(return_value=(payload, {"input_tokens": 1, "output_tokens": 1}))
    docs = [{"location": {}, "spans": [{"id": "E1", "text": "answer is 42"}]}]
    for focus in (False, True):
        await generator.assess_spans("question", docs, [], allow_neighbors=True, allow_rewrite=False, focus=focus)
    original, focused = (call.args for call in generator._request.await_args_list)
    assert focused[0].startswith(original[0])
    assert "shortest complete wording" in focused[0]
    assert "necessary safety qualifications" in focused[0]
    assert focused[1:] == original[1:]


def test_attach_model_header_only_from_same_visible_table():
    text = "目录\n | 型号 | MS-9180B | MS-9200B |\n\n | 电源 | 380V-50Hz(220v50Hz)可选 | 380V-50Hz |\n\n说明"
    quote = " | 电源 | 380V-50Hz(220v50Hz)可选 | 380V-50Hz |"
    start = text.index(quote)
    citation = {"source_id": "one", "evidence_id": "E2", "quote": quote,
                "start_char": start, "end_char": start + len(quote)}
    claim = {"text": "MS-9180B可选220V-50Hz。", "source_id": "one", "quote": quote, "citations": [citation]}
    updated, additions = attach_table_context(claim, {"one": {"id": "one", "text": text}})
    assert len(additions) == 1 and additions[0]["context_role"] == "table_header"
    assert "MS-9180B" in additions[0]["quote"]
    assert text[additions[0]["start_char"]:additions[0]["end_char"]] == additions[0]["quote"]
    assert updated["text"] == claim["text"]
    assert attach_table_context(updated, {"one": {"id": "one", "text": text}})[1] == []
    assert attach_table_context(claim, {})[1] == []
    assert attach_table_context({**claim, "text": "MS-9180BX为380V。"}, {"one": {"text": text}})[1] == []


def test_table_context_cannot_cross_intervening_prose():
    text = "| 型号 | M8 |\n\n以下为另一个表格\n\n| 电源 | 380V |"
    quote = "| 电源 | 380V |"
    start = text.index(quote)
    citation = {"source_id": "one", "quote": quote, "start_char": start, "end_char": len(text)}
    claim = {"text": "M8电压为380V。", "source_id": "one", "quote": quote, "citations": [citation]}
    assert attach_table_context(claim, {"one": {"text": text}})[1] == []


async def test_table_context_in_engine_needs_no_extra_llm_call(settings, alice):
    settings.corrective_evidence_mode = "span"
    settings.corrective_table_context = True
    settings.corrective_max_rounds = 1
    settings.corrective_max_rewrites = 0
    text = ("目录说明。" * 30 + "\n\n | 型号 | MS-9180B | MS-9200B |\n\n"
            " | 最大除湿量 | 180L/D | 200L/D |\n\n | 最大功率 | 4200W | 4200W |\n\n"
            " | 电源 | 380V-50Hz(220v50Hz)可选 | 380V-50Hz |\n\n")
    source = doc("one", text, alice)
    retriever = SimpleNamespace(search=AsyncMock(return_value=([source], ["one"])), neighbor=AsyncMock())

    async def assess_spans(query, documents, retained, **options):
        selected = next(item for item in documents[0]["spans"] if "| 电源 |" in item["text"])
        assert "| 型号 |" not in selected["text"]
        return ({"status": "sufficient", "claims": [{"text": "MS-9180B可选220V-50Hz。", "evidence_ids": [selected["id"]]}],
                 "evidence_ids": [], "neighbors": [], "missing_information": "", "rewrite_query": ""},
                {"input_tokens": 100, "output_tokens": 10})

    generator = SimpleNamespace(assess_spans=AsyncMock(side_effect=assess_spans))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("可选电压是多少？", principal=alice)
    assert not result["abstained"]
    assert result["correction_trace"]["llm_calls"] == 1
    assert result["correction_trace"]["rounds"][0]["table_context_additions"]
    assert len(result["claims"][0]["citations"]) == 2


def span_assessment(status, claims=(), retained=()):
    return {"status": status, "claims": list(claims), "evidence_ids": list(retained), "neighbors": [],
            "missing_information": "", "rewrite_query": ""}, {"input_tokens": 100, "output_tokens": 20}


@pytest.mark.parametrize("enabled,repair_focus", [(False, False), (True, False), (True, True)])
async def test_citation_repair_trigger_and_shared_view(settings, alice, enabled, repair_focus):
    settings.corrective_evidence_mode = "span"
    settings.corrective_span_focus = True
    settings.corrective_citation_repair = enabled
    settings.corrective_citation_repair_focus = repair_focus
    settings.corrective_max_rounds = 1
    source = doc("one", "The supply is 42 V.", alice)
    retriever = SimpleNamespace(search=AsyncMock(return_value=([source], ["one"])), neighbor=AsyncMock())
    invalid = span_assessment("sufficient", [{"text": "42 V", "evidence_ids": ["E1", "E0"]}], ["E1"])
    valid = span_assessment("sufficient", [{"text": "42 V", "evidence_ids": ["E1"]}])
    generator = SimpleNamespace(assess_spans=AsyncMock(side_effect=[invalid, valid]))
    result, read, _, _ = await CorrectiveRAG(retriever, generator, settings).run("Supply voltage?", principal=alice)
    trace = result["correction_trace"]
    assert trace["read_rounds"] == 1 and len(read) == 1
    retriever.search.assert_awaited_once()
    retriever.neighbor.assert_not_called()
    if enabled:
        assert not result["abstained"] and trace["llm_calls"] == 2
        initial, repair = generator.assess_spans.await_args_list
        assert initial.args == repair.args
        assert repair.kwargs["focus"] is True and repair.kwargs["citation_repair"]["errors"][0]["evidence_id"] == "E0"
        assert repair.kwargs["repair_focus"] is repair_focus and "repair_focus" not in initial.kwargs
        assert trace["input_tokens"] == 200 and trace["output_tokens"] == 40
        assert trace["rounds"][0]["citation_repair"]["accepted"] is True
        assert result["claims"][0]["quote"] == source["text"]
    else:
        assert result["abstained"] and trace["llm_calls"] == 1
        assert "citation_repair" not in trace["rounds"][0]


@pytest.mark.parametrize("status", ["sufficient", "partial", "insufficient", "conflict"])
async def test_citation_repair_does_not_run_for_valid_or_incomplete_assessments(settings, alice, status):
    settings.corrective_evidence_mode = "span"
    settings.corrective_citation_repair = True
    settings.corrective_max_rounds = 1
    source = doc("one", "The supply is 42 V.", alice)
    retriever = SimpleNamespace(search=AsyncMock(return_value=([source], ["one"])), neighbor=AsyncMock())
    claims = [{"text": "42 V", "evidence_ids": ["E1"]}] if status == "sufficient" else []
    generator = SimpleNamespace(assess_spans=AsyncMock(return_value=span_assessment(status, claims, ["E0"])))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("Supply voltage?", principal=alice)
    generator.assess_spans.assert_awaited_once()
    assert result["abstained"] == (status != "sufficient")
    assert "citation_repair" not in result["correction_trace"]["rounds"][0]


async def test_failed_repair_keeps_original_retention_and_attempt_budget(settings, alice):
    settings.corrective_evidence_mode = "span"
    settings.corrective_citation_repair = True
    settings.corrective_batch_size = 1
    settings.corrective_max_rounds = 2
    docs = [doc("first", "Source A says 42 V.", alice), doc("second", "Source B says 50 Hz.", alice)]
    retriever = SimpleNamespace(search=AsyncMock(return_value=(docs, [d["id"] for d in docs])), neighbor=AsyncMock())
    invalid = span_assessment("sufficient", [{"text": "42 V", "evidence_ids": ["E0"]}], ["E1"])
    generator = SimpleNamespace(assess_spans=AsyncMock(side_effect=[invalid, span_assessment("insufficient"), invalid]))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("Supply?", principal=alice)
    trace = result["correction_trace"]
    assert result["abstained"] and trace["llm_calls"] == 3 and trace["read_rounds"] == 2
    assert trace["rounds"][0]["citation_repair"]["accepted"] is False
    assert trace["rounds"][1]["retained_before"][0]["quote"] == docs[0]["text"]
    assert "citation_repair" not in trace["rounds"][1]


async def test_repair_cannot_resurrect_unretained_evidence(settings, alice):
    settings.corrective_evidence_mode = "span"
    settings.corrective_citation_repair = True
    settings.corrective_batch_size = 1
    settings.corrective_max_rounds = 2
    docs = [doc("first", "Earlier unretained text", alice), doc("second", "Current text", alice)]
    retriever = SimpleNamespace(search=AsyncMock(return_value=(docs, [d["id"] for d in docs])), neighbor=AsyncMock())
    stale = span_assessment("sufficient", [{"text": "Earlier unretained text", "evidence_ids": ["E1"]}])
    generator = SimpleNamespace(assess_spans=AsyncMock(side_effect=[span_assessment("partial"), stale, stale]))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("question", principal=alice)
    assert result["abstained"]
    trace = result["correction_trace"]
    assert trace["rounds"][1]["citation_repair"]["status"] == "invalid_claims"
    assert generator.assess_spans.await_args.args[1][0]["spans"] == [{"id": "E2", "text": "Current text"}]


async def test_repair_format_exhaustion_is_counted_and_falls_back(settings, alice):
    settings.corrective_evidence_mode = "span"
    settings.corrective_citation_repair = True
    settings.corrective_max_rounds = 1
    source = doc("one", "42 V", alice)
    retriever = SimpleNamespace(search=AsyncMock(return_value=([source], ["one"])), neighbor=AsyncMock())
    diagnostics = [{"error": "invalid JSON"} for _ in range(3)]
    invalid = span_assessment("sufficient", [{"text": "42 V", "evidence_ids": ["E0"]}])
    generator = SimpleNamespace(assess_spans=AsyncMock(side_effect=[invalid,
        StructuredResponseError(diagnostics, {"input_tokens": 300, "output_tokens": 60})]))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("question", principal=alice)
    trace = result["correction_trace"]
    assert result["abstained"] and trace["llm_calls"] == 4 and trace["format_retries"] == 2
    assert trace["input_tokens"] == 400 and trace["output_tokens"] == 80
    assert trace["rounds"][0]["citation_repair"]["status"] == "format_error"


async def test_repair_prompt_preserves_question_and_exact_evidence():
    generator = GroundedGenerator()
    generator._request = AsyncMock(return_value=span_assessment("insufficient"))
    docs = [{"location": {}, "spans": [{"id": "E1", "text": "42 V"}]}]
    diagnostics = {"rejected_claims": [{"text": "wrong", "evidence_ids": ["E0"]}], "errors": [{"evidence_id": "E0"}]}
    await generator.assess_spans("question", docs, [], allow_neighbors=False, allow_rewrite=False, focus=True)
    await generator.assess_spans("question", docs, [], allow_neighbors=False, allow_rewrite=False, focus=True,
                                 citation_repair=diagnostics)
    await generator.assess_spans("question", docs, [], allow_neighbors=False, allow_rewrite=False, focus=True,
                                 citation_repair=diagnostics, repair_focus=True)
    await generator.assess_spans("question", docs, [], allow_neighbors=False, allow_rewrite=False, focus=True, repair_focus=True)
    normal, repair, focused, clean = (call.args for call in generator._request.await_args_list)
    assert repair[0].startswith(normal[0])
    assert repair[1] == {**normal[1], "citation_repair": diagnostics}
    assert repair[2:] == normal[2:]
    assert focused[0].startswith(repair[0]) and "failed draft" in focused[0]
    assert "Never shorten away required facts" in focused[0]
    assert focused[1:] == repair[1:]
    assert generator._request.await_args_list[1].kwargs == generator._request.await_args_list[2].kwargs
    assert clean == normal
