"""Exercise the installed OpenAI SDK with HTTP transport interception, no paid calls."""

import json

import httpx
import pytest
from openai import AsyncOpenAI

from config.settings import load_runtime_settings
from src.generation.generator import GroundedGenerator


async def test_generation_uses_real_sdk_serialization():
    observed = []

    def handler(request):
        observed.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4.1-mini",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "abstained": False,
                                    "claims": [
                                        {
                                            "text": "The TTL is 3600 seconds.",
                                            "source_id": "one",
                                            "quote": "3600 seconds",
                                        }
                                    ],
                                }
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            },
        )

    sdk = AsyncOpenAI(
        api_key="test-key", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    generator = GroundedGenerator(client=sdk)
    try:
        result = await generator.generate("TTL?", [{"id": "one", "text": "TTL is 3600 seconds."}])
        assert not result["abstained"]
        assert observed[0]["response_format"]["json_schema"]["strict"] is True
        assert observed[0]["max_completion_tokens"] == 2048
    finally:
        await generator.close()


async def test_chat_retries_invalid_schema_without_changing_evidence():
    observed = []
    valid = {"status": "partial", "claims": [], "evidence_ids": ["E1"], "neighbors": [],
             "missing_information": "voltage", "rewrite_query": ""}

    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        observed.append(json.loads(request.content))
        payload = {"status": "partial"} if len(observed) == 1 else valid
        return httpx.Response(200, json={
            "id": "fixture", "object": "chat.completion", "created": 0, "model": "fixture-model",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    sdk = AsyncOpenAI(api_key="test-key", base_url="http://local-llm.invalid/v1",
                      http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    generator = GroundedGenerator(client=sdk, model="fixture-model")
    try:
        payload, usage = await generator.assess_spans("Voltage?", [], [], allow_neighbors=False, allow_rewrite=False)
        assert payload == valid
        assert usage["format_retries"] == 1 and usage["input_tokens"] == 20 and usage["output_tokens"] == 10
        assert observed[0]["messages"][1] == observed[1]["messages"][1]
    finally:
        await generator.close()


@pytest.mark.parametrize("first_status", ["completed", "incomplete"])
async def test_deepseek_responses_uses_config_and_validates_claims_locally(tmp_path, monkeypatch, first_status):
    observed = []
    valid = {
        "status": "sufficient",
        "claims": [{"text": "The voltage is 24 V.", "evidence_ids": ["E1"]}],
        "evidence_ids": ["E1"], "neighbors": [], "missing_information": "", "rewrite_query": "",
    }
    env_file = tmp_path / "deepseek.env"
    env_file.write_text(
        "OPENAI_BASE_URL=https://api.deepseek.com\nOPENAI_API_KEY=fixture-key\n"
        "GENERATION_MODEL=deepseek-flash\nGENERATION_API_FORMAT=responses\n", encoding="utf-8",
    )

    def handler(request):
        assert request.url.host == "api.deepseek.com" and request.url.path == "/responses"
        observed.append(json.loads(request.content))
        first = len(observed) == 1
        status = first_status if first else "completed"
        payload = {"status": "sufficient"} if first and status == "completed" else valid
        return httpx.Response(200, json={
            "id": f"fixture-{len(observed)}", "object": "response", "created_at": 0,
            "model": "deepseek-flash", "status": status,
            "output": [{"id": "answer", "role": "assistant", "type": "message", "status": status,
                        "content": [{"type": "output_text", "text": json.dumps(payload), "annotations": []}]}],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}},
        })

    def local_sdk(**kwargs):
        return AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    monkeypatch.setattr("openai.AsyncOpenAI", local_sdk)
    generator = GroundedGenerator.from_settings(load_runtime_settings(env_file))
    documents = [{"spans": [{"id": "E1", "text": "Rated voltage: 24 V."}]}]
    try:
        payload, usage = await generator.assess_spans(
            "Voltage?", documents, [], allow_neighbors=False, allow_rewrite=False,
        )
        assert payload == valid
        assert usage["format_retries"] == 1
        assert (usage["input_tokens"], usage["output_tokens"]) == (20, 10)
        assert observed[0]["model"] == "deepseek-flash"
        assert observed[0]["reasoning"] == {"effort": "none"}
        assert observed[0]["max_output_tokens"] == 4096
        assert observed[0]["text"]["format"]["type"] == "json_schema"
        assert observed[0]["text"]["format"]["name"] == "corrective_span_answer"
        assert observed[0]["input"] == observed[1]["input"]
        assert json.loads(observed[1]["input"])["new_documents"] == documents
    finally:
        await generator.close()
