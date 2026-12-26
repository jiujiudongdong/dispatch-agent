"""Agent 状态定义：只放必要字段。

- history 用 Annotated[list, add]：节点只追加，不覆盖
- retry_count：自检失败重试计数（最多重试 1 次）
- docs 存序列化 dict（可跨 checkpointer 持久化）
"""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    """图状态。"""

    question: str
    query_parts: list[str]
    rewritten: str
    intent: dict[str, Any]
    risk: str  # normal | high
    docs: list[dict[str, Any]]
    answer: str | None
    citations: list[str]
    route: str  # generate | verify | retry | fallback | done
    verify_passed: bool
    verify_reason: str
    degraded: bool
    retry_count: int
    tenant: str
    human_decision: Any
    trace_id: str
    history: Annotated[list[dict[str, Any]], add]


def initial_state(
    question: str,
    *,
    trace_id: str,
    tenant: str = "default",
) -> AgentState:
    """构造一次会话的初始状态。"""
    return {
        "question": question,
        "rewritten": "",
        "intent": {},
        "risk": "normal",
        "docs": [],
        "answer": None,
        "citations": [],
        "route": "",
        "verify_passed": False,
        "verify_reason": "",
        "degraded": False,
        "retry_count": 0,
        "tenant": tenant,
        "trace_id": trace_id,
        "history": [],
    }
