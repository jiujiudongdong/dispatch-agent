"""rewrite 节点：调 rewrite.md 改写问题；LLM 失败降级为原问题。"""

from __future__ import annotations

import time

from agentkit.common.config import RunConfig
from agentkit.risk_platform import check_text
from app.llm import LLM
from app.nodes.common import history_entry, node_logger, token_usage
from app.prompts.loader import load_prompt, render


def rewrite_node(state: dict, *, llm: LLM, run_config: RunConfig) -> dict:
    """改写用户问题为可独立检索的查询。只返回增量字段。"""
    logger = node_logger(state, "rewrite", run_config)
    logger.info("node start")
    started = time.perf_counter()
    question = state.get("question", "")

    prompt = render(load_prompt("rewrite", run_config.prompt_version), question=question)
    rewritten = ""
    try:
        rewritten = (llm(prompt) or "").strip()
    except Exception as exc:  # noqa: BLE001 - 降级策略：失败用原问题
        logger.warning("rewrite failed, fallback to original question", error=repr(exc))
    if not rewritten:
        rewritten = question

    check_text(rewritten)
    usage = token_usage(prompt, rewritten)
    elapsed = int((time.perf_counter() - started) * 1000)
    logger.info("node done", elapsed_ms=elapsed, token_usage=usage)
    return {
        "rewritten": rewritten,
        "history": [history_entry("rewrite", elapsed, usage)],
    }
