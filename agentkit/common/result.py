"""RunResult and RetrievalResult dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalResult:
    """A single retrieved document."""

    content: str
    score: float
    doc_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunResult:
    """Result of a full spec_qa invocation."""

    answer: str | None = None
    docs: list[RetrievalResult] = field(default_factory=list)
    prompt_id: str | None = None
    trace_id: str | None = None
    elapsed_ms: int = 0
    token_usage: dict[str, int] = field(default_factory=dict)

    citations: list[str] | None = None  # 旧入口仅返回 docs 时为 None

    # backward-compat: allow str(result)
    def __str__(self) -> str:
        return self.answer or ""

    def __bool__(self) -> bool:
        return bool(self.answer)

    @property
    def text(self) -> str:
        return self.answer or ""
