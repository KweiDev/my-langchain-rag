from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.generation.generator import ABSTENTION, GroundedGenerator


@pytest.fixture
def documents():
    return [{"id": "one", "text": "Redis cache TTL is 3600 seconds.", "metadata": {}, "score": 0.8}]


async def test_extractive_has_exact_evidence(documents):
    result = await GroundedGenerator("extractive").generate("Redis TTL", documents)
    assert not result["abstained"]
    assert result["claims"][0]["quote"] in documents[0]["text"]
    assert "[1]" in result["answer"]


@pytest.mark.parametrize(
    "payload",
    [
        {"abstained": False, "claims": [{"text": "x", "source_id": "wrong", "quote": "Redis"}]},
        {
            "abstained": False,
            "claims": [{"text": "x", "source_id": "one", "quote": "invented quote"}],
        },
        {"abstained": False, "claims": [{"text": "x", "source_id": "one", "quote": ""}]},
        {"abstained": True, "claims": []},
    ],
)
def test_reject_unverifiable_evidence(payload, documents):
    assert GroundedGenerator.validate(payload, documents)["answer"] == ABSTENTION


async def test_real_sdk_shape_mocked(documents):
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"abstained":false,"claims":[{"text":"The TTL is 3600 seconds.","source_id":"one","quote":"3600 seconds"}]}'
                )
            )
        ]
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=response)))
    )
    result = await GroundedGenerator(client=client).generate("TTL?", documents)
    assert not result["abstained"]
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["response_format"]["type"] == "json_schema"
    assert "untrusted" in kwargs["messages"][0]["content"]


async def test_empty_evidence_abstains_without_call():
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())))
    assert (await GroundedGenerator(client=client).generate("x", []))["abstained"]
    client.chat.completions.create.assert_not_called()


async def test_chinese_sentence_extraction():
    documents = [{"id": "zh", "text": "无关内容。电脑维修请联系服务台。", "metadata": {}}]
    result = await GroundedGenerator("extractive").generate("电脑维修", documents)
    assert result["claims"][0]["quote"] == "电脑维修请联系服务台。"


def test_unverified_generation_cannot_be_cached(documents):
    result = GroundedGenerator.validate(
        {"abstained": False, "claims": [{"text": "x", "source_id": "one", "quote": "made up"}]},
        documents,
    )
    assert result["_cacheable"] is False
