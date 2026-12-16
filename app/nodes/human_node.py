"""human 节点：interrupt 暂停等待人工确认，高风险操作强制走这里。"""

from __future__ import annotations

import time
from typing import Any

from langgraph.types import interrupt

from agentkit.common.config import RunConfig
from app.nodes.common import history_entry, node_logger


def human_node(state: dict, *, run_config: RunConfig) -> dict:
    """请求人工确认；图会在 interrupt 处暂停，恢复后继续。只返回增量字段。"""
    logger = node_logger(state, "human", run_config)
    logger.info("node start")
    started = time.perf_counter()

    payload: dict[str, Any] = {
        "type": "human_confirm",
        "question": state.get("question", ""),
        "intent": state.get("intent") or {},
    }
    logger.info("awaiting human confirmation", payload=payload)
    decision = interrupt(payload)

    elapsed = int((time.perf_counter() - started) * 1000)
    logger.info("node done", elapsed_ms=elapsed, decision=decision)
    return {
        "human_decision": decision,
        "route": "done",
        "history": [history_entry("human", elapsed)],
    }
