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
        return resp.choices[0].message.content or ""
