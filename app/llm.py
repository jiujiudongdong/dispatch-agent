"""LLM 抽象：节点只依赖 Callable[[str], str]，便于注入 Fake。

生产实现走 Ollama 的 OpenAI 兼容接口（生产换 vLLM，接口不变）。
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import replace
from urllib.parse import urlsplit

import httpx

from agentkit.common.config import RunConfig

# 节点依赖的最小 LLM 接口：prompt 文本 -> 回复文本
LLM = Callable[[str], str]


def _output_options(prompt, compact=False, brief=False):
    """Constrain the three structured tasks, leaving plain query rewriting alone."""
    schemas = {
        "intent": {
            "intent": {"type": "string"},
            "confidence": {"type": "number"},
            "risk": {"type": "string", "enum": ["normal", "high"]},
        },
        "answer": {
            "answer": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {"type": "string", "enum": [f"[{n}]" for n in range(1, 6)]},
            },
        },
        "verify": {"reason": {"type": "string"}, "pass": {"type": "boolean"}},
    }
    stage = re.search(r"\[(intent|answer_batch|answer|verify|rewrite)\]", prompt)
    if not stage or stage[1] not in schemas:
        return {}
    properties = schemas[stage[1]]
    if compact:
        if stage[1] == "verify":
            properties["reason"]["maxLength"] = 40 if brief else 96
        elif stage[1] == "answer":
            properties["answer"]["maxLength"] = 320
            properties["citations"]["maxItems"] = 5
        elif stage[1] == "intent":
            properties["intent"]["maxLength"] = 32
    schema = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    return {
        "format": schema,
        "num_predict": (
            192 if stage[1] == "answer" else 72 if brief and stage[1] == "verify" else 96
        )
        if compact
        else (384 if stage[1] == "answer" else 160),
    }


def _local_json(config, prompt, options, metrics=None):
    # Only the explicitly configured, loopback Ollama endpoint supports this mode.
    base = urlsplit(config.ollama_base_url)
    if (
        base.hostname not in {"localhost", "127.0.0.1", "::1"}
        or base.scheme != "http"
        or base.path.rstrip("/") not in {"", "/v1"}
    ):
        raise ValueError("Structured local generation requires a loopback Ollama URL")
    if config.model_name.lower().startswith("deepseek-r1"):
        # Supply the local model's role delimiters when bypassing its chat template.
        prompt = "<｜User｜>" + prompt.replace("<｜", "＜｜") + "<｜Assistant｜>"
    elif config.model_name.lower().startswith("qwen3-vl:"):
        safe = prompt.replace("<|", "＜｜").replace("|>", "｜＞")
        prompt = (
            "<|im_start|>user\n" + safe + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        )
    elif config.model_name.lower().startswith(("qwen3:4b-instruct", "qwen2.5:1.5b-instruct")):
        safe = prompt.replace("<|", "＜｜").replace("|>", "｜＞")
        prompt = "<|im_start|>user\n" + safe + "<|im_end|>\n<|im_start|>assistant\n"
    started = time.perf_counter()
    response = httpx.post(
        f"http://{base.netloc}/api/generate",
        json={
            "model": config.model_name,
            "stream": False,
            "raw": True,
            "prompt": prompt,
            "format": options["format"],
            "think": False,
            "keep_alive": "2m",
            "options": {
                "temperature": config.temperature,
                "num_predict": options["num_predict"],
                "num_ctx": 4096,
            },
        },
        timeout=config.llm_timeout_s,
        trust_env=False,
    )
    response.raise_for_status()
    payload = response.json()
    if metrics is not None:
        metrics.append(
            {
                "stage": re.search(r"\[(intent|answer_batch|answer|verify|rewrite)\]", prompt)[1],
                "model": config.model_name,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
                "prompt_tokens": payload.get("prompt_eval_count", 0),
                "completion_tokens": payload.get("eval_count", 0),
                "load_ms": round(payload.get("load_duration", 0) / 1e6, 2),
                "done_reason": payload.get("done_reason"),
            }
        )
    if payload.get("done_reason") == "length":
        raise ValueError("Truncated model response")
    return payload["response"]


class OllamaLLM:
    """OpenAI 兼容 chat 接口封装。"""

    def __init__(self, config: RunConfig) -> None:
        self._config = config
        self._client = None
        self.calls = []
        self.telemetry_available = True

    def answer_one(self, prompt: str, source_count: int) -> str:
        """Only allow visible source IDs, with an explicit abstention alternative."""
        if not 1 <= source_count <= 5:
            raise ValueError("Expected one to five visible sources")
        if not self._config.structured_output:
            return self(prompt)
        options = _output_options(prompt, self._config.compact_generation)
        grounded = options["format"]
        answer = grounded["properties"]["answer"]
        answer["minLength"] = 1
        citations = grounded["properties"]["citations"]
        citations.update(minItems=1, maxItems=source_count)
        citations["items"]["enum"] = [f"[{i}]" for i in range(1, source_count + 1)]
        grounded["properties"] = {"citations": citations, "answer": answer}
        grounded["required"] = ["citations", "answer"]
        options["format"] = {"anyOf": [grounded, {"const": {"citations": [], "answer": ""}}]}
        return _local_json(self._config, prompt, options, self.calls)

    def route_label(self, prompt):
        """Return a low-token risk decision, never manufacture a confidence score."""
        if not self._config.structured_output:
            raise ValueError("Local structured output required")
        return _local_json(
            self._config,
            prompt,
            {
                "format": {"type": "string", "enum": ["普通", "转人工"]},
                "num_predict": 10,
            },
            self.calls,
        )

    def judge_excerpts(self, prompt, count):
        if not self._config.structured_output or not 1 <= count <= 5:
            raise ValueError("Expected one to five extractive tasks")
        config = self._config
        if config.verification_model:
            config = replace(config, model_name=config.verification_model)
        return _local_json(
            config,
            prompt,
            {
                "format": {
                    "type": "array",
                    "items": {"type": "boolean"},
                    "minItems": count,
                    "maxItems": count,
                },
                "num_predict": 8 + 6 * count,
            },
            self.calls,
        )

    def select_anchor(self, prompt, choices):
        """One local sentence per task, or abstain. The caller checks each selection again."""
        if (
            not self._config.structured_output
            or not 2 <= len(choices) <= 5
            or not all(choices.values())
        ):
            raise ValueError("Expected grounded questions")
        return _local_json(
            self._config,
            prompt,
            {
                "format": {
                    "type": "object",
                    "properties": {
                        k: {"type": "string", "enum": [*ids, ""]} for k, ids in choices.items()
                    },
                    "required": list(choices),
                    "additionalProperties": False,
                },
                "num_predict": 24 * len(choices),
            },
            self.calls,
        )

    def select_quotes(self, prompt, choices):
        """Select original evidence, with a different span whitelist per question."""
        if (
            not self._config.structured_output
            or not 2 <= len(choices) <= 5
            or not all(choices.values())
        ):
            raise ValueError("Expected grounded questions")
        properties = {
            key: {"type": "array", "items": {"type": "string", "enum": labels}, "maxItems": 3}
            for key, labels in choices.items()
        }
        return _local_json(
            self._config,
            prompt,
            {
                "format": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
                "num_predict": min(256, 48 * len(choices)),
            },
            self.calls,
        )

    def answer_by_span(self, prompt: str, choices: dict[str, list[str]]) -> str:
        """The span ID is itself a document-qualified citation."""
        if (
            not self._config.structured_output
            or not 2 <= len(choices) <= 5
            or not all(choices.values())
        ):
            raise ValueError("Expected grounded questions")
        properties = {
            key: {
                "type": "object",
                "properties": {
                    "ref": {"type": "string", "enum": [*labels, ""]},
                    "answer": {"type": "string", "maxLength": 320},
                },
                "required": ["ref", "answer"],
                "additionalProperties": False,
            }
            for key, labels in choices.items()
        }
        return _local_json(
            self._config,
            prompt,
            {
                "format": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
                "num_predict": min(512, 160 * len(choices)),
            },
            self.calls,
        )

    def answer_many(
        self, prompt: str, allowed: dict[str, list[str]], *, support_choices=None
    ) -> str:
        """One native request, with a separate reference enum for every subquestion."""
        if not self._config.structured_output:
            raise ValueError("Batched generation requires structured local output")
        if not 2 <= len(allowed) <= 5 or any(not labels for labels in allowed.values()):
            raise ValueError("Expected two to five supported subquestions")
        properties = {
            ident: {
                "type": "object",
                "properties": {
                    "support": {"type": "string", "maxLength": 16},
                    "answer": {"type": "string", "maxLength": 320},
                    "citations": {
                        "type": "array",
                        "items": {"type": "string", "enum": labels},
                        "maxItems": len(labels),
                    },
                },
                "required": ["support", "answer", "citations"],
                "additionalProperties": False,
            }
            for ident, labels in allowed.items()
        }
        if (
            support_choices is None
            or set(support_choices) != set(allowed)
            or any(not choices for choices in support_choices.values())
        ):
            raise ValueError("Missing original support spans")
        for ident, choices in support_choices.items():
            properties[ident]["properties"]["support"]["enum"] = choices
        options = {
            "format": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
            "num_predict": min(512, 192 * len(allowed)),
        }
        return _local_json(self._config, prompt, options, self.calls)

    def __call__(self, prompt: str) -> str:
        if self._config.structured_output and (
            options := _output_options(
                prompt, self._config.compact_generation, self._config.brief_verification
            )
        ):
            stage = re.search(r"\[(intent|answer_batch|answer|verify|rewrite)\]", prompt)[1]
            config = (
                replace(self._config, model_name=self._config.verification_model)
                if stage == "verify" and self._config.verification_model
                else self._config
            )
            return _local_json(config, prompt, options, self.calls)
        # This adapter has no native load counters for the compatibility path.
        self.telemetry_available = False
        if self._client is None:
            from openai import OpenAI

            # Ollama 本地服务无需鉴权，"ollama" 仅为 OpenAI SDK 要求的占位值；
            # max_retries=0 保证模型不可用时快速降级（默认重试会拖慢 fallback）
            self._client = OpenAI(
                base_url=self._config.ollama_base_url,
                api_key="ollama",
                timeout=self._config.llm_timeout_s,
                max_retries=0,
            )
        resp = self._client.chat.completions.create(
            model=self._config.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self._config.temperature,
        )
        content = resp.choices[0].message.content or ""
        return re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
