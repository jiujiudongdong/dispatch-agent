"""fallback 节点：固定兜底话术，不做任何生成。"""

from __future__ import annotations

import time

from agentkit.common.config import RunConfig
from app.nodes.common import history_entry, node_logger
from app.prompts.loader import load_prompt, render


def fallback_node(state: dict, *, run_config: RunConfig) -> dict:
    """直接渲染 fallback.md 固定话术（不调用 LLM）。只返回增量字段。"""
    logger = node_logger(state, "fallback", run_config)
    logger.info("node start")
    started = time.perf_counter()

    template = load_prompt("fallback", run_config.prompt_version)
    answer = render(template, question=state.get("question", ""))

    elapsed = int((time.perf_counter() - started) * 1000)
    logger.info("node done", elapsed_ms=elapsed)
    return {
        "answer": answer,
        "route": "done",
        "history": [history_entry("fallback", elapsed)],
    }
