from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.agents.corrective import CorrectiveRAG
from src.retrieval.embeddings import EmbeddingInputTooLong
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.ranking import balanced_ranked_ids
from src.retrieval.targeted_expansion import select_missing_subquestions, split_independent_questions
from src.retrieval.vector_store import VectorStoreManager
from tests.conftest import HashEmbeddings
from tests.test_constrained_reretrieval import configure, response
from tests.test_corrective import doc


QUESTION = "请逐项回答以下工业技术核查事项。1. 泵的额定压力是多少？\n2. 电机轴承的润滑周期是多少？\n3. S7-1200 ERROR 指示灯颜色是什么？"


def test_target_selection_and_original_text_only():
    selected = select_missing_subquestions(QUESTION, "第1项已有证据支持；第2项缺少原文；第3项未明确。", 4)
    assert [t["index"] for t in selected["targets"]] == [2, 3]
    assert [t["query"] for t in selected["targets"]] == ["电机轴承的润滑周期是多少？", "S7-1200 ERROR 指示灯颜色是什么？"]
    selected = select_missing_subquestions(QUESTION, "缺少电机轴承润滑周期，猜测是999小时。", 4)
    assert [t["index"] for t in selected["targets"]] == [2]
    assert "999" not in selected["targets"][0]["query"]
    selected = select_missing_subquestions(QUESTION, "第1项缺少证据；第2项缺少证据；第3项缺少证据", 2)
    assert len(selected["targets"]) == 2 and selected["omitted_indices"] == [3]


def test_shared_conditions_and_dependent_questions():
    parts = split_independent_questions("在环境温度40℃的S7-1200系统中：\n1. CPU状态灯有哪些？\n2. 电源额定值是多少？")
    assert len(parts) == 2 and all(p["query"].startswith("在环境温度40℃") for p in parts)
    assert len(split_independent_questions("水泵的额定压力是多少？电机轴承的润滑周期是多少？")) == 2
    assert not split_independent_questions("额定压力是多少？它的允许偏差为多少？")
    assert not split_independent_questions("1. 如何计算额定电流？\n2. 根据上述结果选择哪个熔断器？")
    assert not split_independent_questions("1. 如何校准传感器？\n3. 需要什么工具？")
    assert not select_missing_subquestions(QUESTION, "当前证据不足", 4)["targets"]
    assert balanced_ranked_ids([["a", "b", "c"], ["a", "d", "e"]], 3, exclude=["a"]) == ["b", "d", "c"]


def configure_e3(settings):
    configure(settings)
    settings.corrective_reretrieve_query_mode = "original"
    settings.corrective_reretrieve_reuse_request = True
    settings.corrective_targeted_reretrieve = True


@pytest.mark.parametrize("fallback", (False, True))
async def test_e3_only_after_exhaustion_without_extra_model_judgment(settings, alice, fallback):
    configure_e3(settings)
    initial = [doc(str(i), "其他技术资料", alice, i) for i in range(20)]
    added = [doc(f"new{i}", "轴承润滑周期", alice, i + 20) for i in range(10)]
    search = AsyncMock(side_effect=[(initial, [d["id"] for d in initial]), (added, [d["id"] for d in added])])
    targeted = AsyncMock(side_effect=EmbeddingInputTooLong() if fallback else None,
                         return_value=(added, [d["id"] for d in added]))
    context = SimpleNamespace(diagnostics=lambda: {})
    retriever = SimpleNamespace(search=search, search_subqueries=targeted, neighbor=AsyncMock(),
                                create_request_context=lambda **_: context)
    generator = SimpleNamespace(assess_spans=AsyncMock(return_value=response("partial", "第2项电机轴承润滑周期未明确")))
    result, read, _, _ = await CorrectiveRAG(retriever, generator, settings).run(QUESTION, principal=alice)
    trace = result["correction_trace"]
    e = trace["constrained_reretrieval"]
    assert e["mode"] == ("original" if fallback else "targeted")
    assert e["read_before"] == 20 and e["round_before"] == 4
    assert e["read_after"] == 10 and e["rounds_after"] == 2 and len(read) == 30
    targeted.assert_awaited_once()
    assert targeted.await_args.args == (["电机轴承的润滑周期是多少？"], 20, 10)
    assert targeted.await_args.kwargs["exclude"] == frozenset(str(i) for i in range(20))
    assert targeted.await_args.kwargs["request_context"] is context
    assert search.await_count == (2 if fallback else 1)
    assert generator.assess_spans.await_count == 6
    assert all(call.args[0] == QUESTION and not call.kwargs["allow_rewrite"] for call in generator.assess_spans.await_args_list)


async def test_e3_single_query_preserves_e2(settings, alice):
    configure_e3(settings)
    initial = [doc("one", "轴承润滑信息", alice)]
    search = AsyncMock(side_effect=[(initial, ["one"]), ([], [])])
    targeted = AsyncMock()
    retriever = SimpleNamespace(search=search, search_subqueries=targeted, neighbor=AsyncMock(),
                                create_request_context=lambda **_: SimpleNamespace(diagnostics=lambda: {}))
    generator = SimpleNamespace(assess_spans=AsyncMock(return_value=response("partial", "缺少轴承润滑周期")))
    result, _, _, _ = await CorrectiveRAG(retriever, generator, settings).run("轴承润滑周期是多少？", principal=alice)
    targeted.assert_not_awaited()
    assert search.await_count == 2 and search.await_args.args[1] == 50
    assert result["correction_trace"]["constrained_reretrieval"]["mode"] == "original"


async def test_parallel_hybrid_scope_balance_and_original_vector_reuse(settings, alice, bob):
    settings.min_similarity = 0
    embeddings = HashEmbeddings()
    store = VectorStoreManager(settings, embeddings=embeddings)
    retriever = HybridRetriever(store, settings)
    try:
        source = await store.add_documents([{"text": text} for text in
            ("pump pressure", "pump maintenance", "motor load", "motor oil", "motor temperature")], principal=alice)
        await store.add_document("pump motor private", principal=bob)
        await store.add_document("pump motor unrelated source", principal=alice)
        filters = {"document_id": {"$eq": source["document_id"]}}
        options = {"principal": alice, "filters": filters, "epoch": "target-1"}
        context = retriever.create_request_context(**options)
        initial, _ = await retriever.search("pump motor", 1, request_context=context, **options)
        excluded = [initial[0]["id"]]
        one, _ = await retriever.search_subqueries(["pump", "motor"], 5, 3, exclude=excluded, request_context=context, workers=1, **options)
        two, _ = await retriever.search_subqueries(["pump", "motor"], 5, 3, exclude=excluded, request_context=context, workers=2, **options)
        assert [d["id"] for d in one] == [d["id"] for d in two]
        assert len(two) == 3 and len({d["id"] for d in two}) == 3
        assert all(alice.owns(d["metadata"]) and d["metadata"]["document_id"] == source["document_id"]
                   and d["id"] not in excluded for d in two)
        count = embeddings.calls
        await retriever.search("pump motor", 5, request_context=context, **options)
        assert embeddings.calls == count and retriever.sparse_cache_builds == 1
        assert context.diagnostics()["embedding_reuses"] == 1 and context.diagnostics()["sparse_reuses"] == 3
        for principal, scope, epoch in ((bob, filters, "target-1"), (alice, None, "target-1"), (alice, filters, "target-2")):
            with pytest.raises(PermissionError):
                await retriever.search_subqueries(["pump"], 5, 3, principal=principal, filters=scope,
                                                  epoch=epoch, request_context=context)
    finally:
        await store.close()
