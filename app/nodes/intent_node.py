"""intent 节点：调 intent.md 输出结构化 JSON；置信度 < 0.5 归 unknown。"""

from __future__ import annotations

import time

from agentkit.common.config import RunConfig
from app.llm import LLM
from app.nodes.common import history_entry, node_logger, parse_json_object, token_usage
from app.prompts.loader import load_prompt, render

CONFIDENCE_FLOOR = 0.5


def intent_node(state: dict, *, llm: LLM, run_config: RunConfig) -> dict:
    """识别意图与风险等级。只返回增量字段。"""
    logger = node_logger(state, "intent", run_config)
    logger.info("node start")
    started = time.perf_counter()
    question = state.get("question") or state.get("rewritten", "")

    prompt = render(load_prompt("intent", run_config.prompt_version), question=question)
    raw = ""
    payload: dict = {}
    confidence = 0.0
    try:
        raw = llm(prompt) or ""
        payload = parse_json_object(raw)
        confidence = float(payload.get("confidence") or 0.0)
    except Exception as exc:  # noqa: BLE001 - 无法判断时归 unknown
        logger.warning("intent failed, mark unknown", error=repr(exc))
        payload = {}
        confidence = 0.0

    intent_type = str(payload.get("intent") or "unknown")
    if confidence < CONFIDENCE_FLOOR:
        intent_type = "unknown"
    risk = str(payload.get("risk") or "normal")
    if risk != "normal":
        risk = "high"

    usage = token_usage(prompt, raw)
    elapsed = int((time.perf_counter() - started) * 1000)
    logger.info("node done", elapsed_ms=elapsed, token_usage=usage, intent=intent_type)
    return {
        "intent": {"intent": intent_type, "confidence": confidence, "risk": risk},
        "risk": risk,
        "history": [history_entry("intent", elapsed, usage)],
    }
