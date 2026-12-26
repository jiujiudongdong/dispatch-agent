"""LLM 抽象：节点只依赖 Callable[[str], str]，便于注入 Fake。

生产实现走 Ollama 的 OpenAI 兼容接口（生产换 vLLM，接口不变）。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from urllib.parse import urlsplit

import httpx

from agentkit.common.config import RunConfig

# 节点依赖的最小 LLM 接口：prompt 文本 -> 回复文本
LLM = Callable[[str], str]


def _output_options(prompt):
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
        "verify": {"pass": {"type": "boolean"}, "reason": {"type": "string"}},
    }
    stage = re.search(r"\[(intent|answer|verify|rewrite)\]", prompt)
    if not stage or stage[1] not in schemas:
        return {}
    properties = schemas[stage[1]]
    schema = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    return {"format": schema, "num_predict": 384 if stage[1] == "answer" else 160}


def _local_json(config, prompt, options):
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
    response = httpx.post(
        f"http://{base.netloc}/api/generate",
        json={
            "model": config.model_name,
            "stream": False,
            "raw": True,
            "prompt": prompt,
            "format": options["format"],
            "options": {"temperature": config.temperature, "num_predict": options["num_predict"]},
        },
        timeout=config.llm_timeout_s,
        trust_env=False,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("done_reason") == "length":
        raise ValueError("Truncated model response")
    return payload["response"]


class OllamaLLM:
    """OpenAI 兼容 chat 接口封装。"""

    def __init__(self, config: RunConfig) -> None:
        self._config = config
        self._client = None

    def __call__(self, prompt: str) -> str:
        if self._config.structured_output and (options := _output_options(prompt)):
            return _local_json(self._config, prompt, options)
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
