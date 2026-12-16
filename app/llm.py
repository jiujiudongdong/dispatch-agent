"""LLM 抽象：节点只依赖 Callable[[str], str]，便于注入 Fake。

生产实现走 Ollama 的 OpenAI 兼容接口（生产换 vLLM，接口不变）。
"""

from __future__ import annotations

from collections.abc import Callable

from agentkit.common.config import RunConfig

# 节点依赖的最小 LLM 接口：prompt 文本 -> 回复文本
LLM = Callable[[str], str]


class OllamaLLM:
    """OpenAI 兼容 chat 接口封装。"""

    def __init__(self, config: RunConfig) -> None:
        self._config = config
        self._client = None

    def __call__(self, prompt: str) -> str:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(base_url=self._config.ollama_base_url, api_key="ollama")
        resp = self._client.chat.completions.create(
            model=self._config.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=self._config.temperature,
        )
        return resp.choices[0].message.content or ""
