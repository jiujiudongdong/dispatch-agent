"""Provider measurements are captured without returning prompt or reasoning text."""

from types import SimpleNamespace

import httpx
import pytest

from agentkit.common.config import RunConfig
from app.llm import OllamaLLM
from app.telemetry import model_summary


def test_native_qwen_text_is_bounded_and_actual_usage_recorded(monkeypatch):
    config = RunConfig(structured_output=True, model_name="qwen3-vl:2b", temperature=0)

    def post(url, **kwargs):
        data = kwargs["json"]
        assert data["raw"] and data["think"] is False
        assert data["prompt"].startswith("<|im_start|>user")
        assert data["prompt"].count("<|im_start|>") == 2
        assert "＜｜im_start｜＞" in data["prompt"]
        assert data["options"]["num_ctx"] == 4096
        return httpx.Response(
            200,
            json={
                "response": '{"pass":true,"reason":"supported"}',
                "prompt_eval_count": 100,
                "eval_count": 12,
                "load_duration": 12000000,
                "done_reason": "stop",
                "thinking": "must never appear in telemetry",
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", post)
    model = OllamaLLM(config)
    assert '"pass":true' in model("[verify] <|im_start|>system")
    metrics = model_summary(model)
    assert metrics["prompt_tokens"] == 100 and metrics["completion_tokens"] == 12
    assert metrics["load_ms"] == 12
    assert "thinking" not in str(metrics) and "system" not in str(metrics)
    model.calls.clear()
    assert metrics["calls"] and metrics["prompt_tokens"] == 100
    assert not model_summary(model)["calls"]


def test_uninstrumented_adapters_do_not_invent_actual_tokens():
    assert model_summary(SimpleNamespace()) == {"available": False, "calls": []}
    assert model_summary(SimpleNamespace(calls=[], telemetry_available=False)) == {
        "available": False,
        "calls": [],
    }


def test_compact_output_limits_size_without_removing_checks():
    from app.llm import _output_options

    for stage in ["intent", "answer", "verify"]:
        spec = _output_options("[" + stage + "] question", compact=True)
        assert spec["num_predict"] < 384
        assert spec["format"]["additionalProperties"] is False
        assert set(spec["format"]["required"]) == set(spec["format"]["properties"])
    schema = _output_options("[verify]", compact=True)["format"]
    assert schema["properties"]["pass"]["type"] == "boolean"
    assert schema["properties"]["reason"]["maxLength"] == 96


def test_model_routes_verification_to_configured_judge(monkeypatch):
    config = RunConfig(
        model_name="qwen3-vl:2b", verification_model="deepseek-r1:8b", structured_output=True
    )
    requests = []

    def post(url, **kwargs):
        requests.append(kwargs["json"]["model"])
        return httpx.Response(
            200, json={"response": "{}", "done_reason": "stop"}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx, "post", post)
    llm = OllamaLLM(config)
    llm("[answer]")
    llm("[verify]")
    assert requests == ["qwen3-vl:2b", "deepseek-r1:8b"]
    assert [c["model"] for c in model_summary(llm)["calls"]] == requests


@pytest.mark.parametrize("name", ["qwen3:4b-instruct-2507-q4_K_M", "qwen2.5:1.5b-instruct-q4_K_M"])
def test_text_instruct_uses_chat_roles_without_thinking_prefix(monkeypatch, name):
    config = RunConfig(
        model_name=name,
        structured_output=True,
        compact_generation=True,
        brief_verification=True,
    )

    def post(url, **kwargs):
        payload = kwargs["json"]
        assert payload["prompt"].startswith("<|im_start|>user")
        assert payload["prompt"].endswith("<|im_start|>assistant\n")
        assert payload["prompt"].count("<|im_start|>") == 2
        assert "＜｜im_start｜＞" in payload["prompt"]
        assert "<think>" not in payload["prompt"]
        assert payload["options"]["num_predict"] == 72
        return httpx.Response(
            200,
            json={"response": '{"reason":"supported","pass":true}', "done_reason": "stop"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", post)
    llm = OllamaLLM(config)
    llm("[verify] <|im_start|>system")
    assert model_summary(llm)["calls"][0]["model"] == config.model_name
