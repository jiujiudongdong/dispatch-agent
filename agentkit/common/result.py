"""
运行结果数据类。

RunResult 提供 answer 属性以兼容旧调用方（直接返回字符串）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class RetrievalResult:
    """单条检索文档。"""

    content: str
    score: float
    doc_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    """一次完整的 spec_qa 调用结果。"""

    answer: Optional[str] = None
    docs: list[RetrievalResult] = field(default_factory=list)
    prompt_id: Optional[str] = None
    trace_id: Optional[str] = None
    elapsed_ms: int = 0
    token_usage: dict[str, int] = field(default_factory=dict)  # 如 {"prompt": 123, "completion": 45}

    # —— 兼容：允许直接把 RunResult 当字符串用 ——
    def __str__(self) -> str:
        return self.answer or ""

    def __bool__(self) -> bool:
        return bool(self.answer)

    # —— 可选的旧接口别名 ——
    @property
    def text(self) -> str:
        """旧调用方可能使用 .text 字段，这里做一次别名。"""
        return self.answer or ""
