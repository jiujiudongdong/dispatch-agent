"""verify 节点：调 verify.md 自检；不通过重试一次，仍不通过降级为仅返回引用原文。"""

from __future__ import annotations

import time

from agentkit.common.config import RunConfig
from app.llm import LLM
from app.nodes.common import (
    citations_text,
    context_from_docs,
    history_entry,
    node_logger,
    parse_json_object,
    token_usage,
)
from app.prompts.loader import load_prompt, render

MAX_RETRY = 1


def verify_node(state: dict, *, llm: LLM, run_config: RunConfig) -> dict:
    """自检答案。只返回增量字段。"""
    logger = node_logger(state, "verify", run_config)
    logger.info("node start")
    started = time.perf_counter()
    retry_count = int(state.get("retry_count") or 0)
    question = state.get("rewritten") or state.get("question", "")
    answer = state.get("answer") or ""
    context = context_from_docs(state.get("docs") or [])

    prompt = render(
        load_prompt("verify", run_config.prompt_version),
        question=question,
        answer=answer,
        citations=str(state.get("citations") or []),
        context=context,
    )
    raw = ""
    passed = False
    reason = "verify failed"
    try:
        raw = llm(prompt) or ""
        payload = parse_json_object(raw)
        passed = payload.get("pass") is True
        reason = str(payload.get("reason") or "")
    except Exception as exc:  # noqa: BLE001 - 自检失败按不通过处理
        logger.warning("verify llm failed, treat as not passed", error=repr(exc))

    usage = token_usage(prompt, raw)
    elapsed = int((time.perf_counter() - started) * 1000)

    # 即使模型声称自检通过，也要求逐条引用可追溯到本轮检索结果。
    citations = state.get("citations") or []
    sources = set()
    for doc in state.get("docs") or []:
        metadata = doc.get("metadata") or {}
        sources.update([doc.get("doc_id"), metadata.get("file"), *(metadata.get("nums") or [])])
    if not citations or any(not c or c not in sources for c in citations):
        passed = False
        reason = "缺少可验证的来源"
    if passed:
        logger.info("node done", elapsed_ms=elapsed, token_usage=usage, passed=True)
        return {
            "verify_passed": True,
            "verify_reason": reason,
            "route": "done",
            "history": [history_entry("verify", elapsed, usage, passed=True)],
        }

    if retry_count < MAX_RETRY:
        logger.info("node done", elapsed_ms=elapsed, token_usage=usage, retry=True)
        return {
            "verify_passed": False,
            "verify_reason": reason,
            "retry_count": retry_count + 1,
            "route": "retry",
            "history": [history_entry("verify", elapsed, usage, retry=True)],
        }

    # 两次不通过：降级为仅返回引用原文
    degraded_answer = citations_text(state.get("docs") or [])
    logger.warning("verify failed twice, degrade to citations only")
    return {
        "verify_passed": False,
        "verify_reason": reason,
        "answer": degraded_answer or None,
        "citations": [],
        "degraded": True,
        "route": "done",
        "history": [history_entry("verify", elapsed, usage, degraded=True)],
    }
