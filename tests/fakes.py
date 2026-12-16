"""测试替身：Fake LLM 与 Fake Retriever（CI 不起真实模型/向量库）。"""

from __future__ import annotations

from dataclasses import asdict

from agentkit.common.result import RetrievalResult

DEFAULT_INTENT = '{"intent": "query", "confidence": 0.9, "risk": "normal"}'
DEFAULT_ANSWER = '{"answer": "依据 GB/T 19001-2016 应满足要求。", "citations": ["GB/T 19001-2016"]}'
DEFAULT_VERIFY = '{"pass": true, "reason": "ok"}'


class FakeLLM:
    """按提示词模板中的节点标记分发确定性回复。"""

    def __init__(
        self,
        *,
        rewrite: str = "改写后的合成问题",
        intent: str = DEFAULT_INTENT,
        answer: str = DEFAULT_ANSWER,
        verify: str = DEFAULT_VERIFY,
    ) -> None:
        self.rewrite = rewrite
        self.intent = intent
        self.answer = answer
        self.verify = verify

    def __call__(self, prompt: str) -> str:
        if "[rewrite]" in prompt:
            return self.rewrite
        if "[intent]" in prompt:
            return self.intent
        if "[answer]" in prompt:
            return self.answer
        if "[verify]" in prompt:
            return self.verify
        return ""


def doc_dict(num: str = "GB/T 19001-2016") -> dict:
    """与 retrieve 节点落库结构一致的文档 dict。"""
    return asdict(
        RetrievalResult(
            content=f"包含 {num} 的合成正文。",
            score=0.9,
            doc_id=f"doc:{num}",
            metadata={"file": "合成规范.docx", "nums": [num]},
        )
    )


def fake_retriever(query: str, config, tenant: str = "default") -> list[RetrievalResult]:
    return [
        RetrievalResult(
            content="包含 GB/T 19001-2016 的合成正文。",
            score=0.9,
            doc_id="doc:1",
            metadata={"file": "合成规范.docx", "nums": ["GB/T 19001-2016"]},
        )
    ]


def empty_retriever(query: str, config, tenant: str = "default") -> list[RetrievalResult]:
    return []


def broken_llm(prompt: str) -> str:
    raise RuntimeError("model service down")
