"""generate 节点：调 answer.md 生成答案与引用；失败置 route=fallback。"""

from __future__ import annotations

import time

from agentkit.common.config import RunConfig
from app.llm import LLM
from app.nodes.common import (
    context_from_docs,
    history_entry,
    node_logger,
    parse_json_object,
    token_usage,
)
from app.prompts.loader import load_prompt, render


def generate_node(state: dict, *, llm: LLM, run_config: RunConfig) -> dict:
    """基于召回上下文生成答案。只返回增量字段。"""
    logger = node_logger(state, "generate", run_config)
    logger.info("node start")
    started = time.perf_counter()
    question = state.get("question") or state.get("rewritten", "")
    context = context_from_docs(state.get("docs") or [])

    prompt = render(
        load_prompt("answer", run_config.prompt_version),
        question=question,
        context=context,
    )
    raw = ""
    try:
        raw = llm(prompt) or ""
    except Exception as exc:  # noqa: BLE001 - 生成失败走 fallback，不抛 500
        logger.error("generate failed, route fallback", error=repr(exc))
        usage = token_usage(prompt, "")
        elapsed = int((time.perf_counter() - started) * 1000)
        return {
            "answer": None,
            "citations": [],
            "route": "fallback",
            "history": [history_entry("generate", elapsed, usage, failed=True)],
        }

    payload = parse_json_object(raw)
    if payload:
        answer = str(payload.get("answer") or "").strip()
        refs = payload.get("citations")
        citations = [str(c) for c in refs] if isinstance(refs, list) else []
    else:
        answer = raw.strip()
        citations = []

    route = "verify" if answer else "fallback"
    usage = token_usage(prompt, raw)
    elapsed = int((time.perf_counter() - started) * 1000)
    logger.info("node done", elapsed_ms=elapsed, token_usage=usage, route=route)
    return {
        "answer": answer or None,
        "citations": citations,
        "route": route,
        "history": [history_entry("generate", elapsed, usage)],
    }
