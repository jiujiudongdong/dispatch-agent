"""verify 节点：调 verify.md 自检；不通过重试一次，仍不通过降级为仅返回引用原文。"""

from __future__ import annotations

import json
import time

from agentkit.common.config import RunConfig
from app.llm import LLM
from app.nodes.common import (
    citations_text,
    evidence_for,
    focused_context,
    history_entry,
    node_logger,
    parse_json_object,
    token_usage,
)
from app.nodes.excerpts import render_selection
from app.prompts.loader import load_prompt, render

MAX_RETRY = 1


def verify_node(state: dict, *, llm: LLM, run_config: RunConfig) -> dict:
    """自检答案。只返回增量字段。"""
    logger = node_logger(state, "verify", run_config)
    logger.info("node start")
    started = time.perf_counter()
    retry_count = int(state.get("retry_count") or 0)
    question = state.get("question") or state.get("rewritten", "")
    answer = state.get("answer") or ""
    docs = state.get("docs") or []
    evidence = evidence_for(docs, state.get("citations") or [])
    required = {n for doc in docs for n in doc.get("metadata", {}).get("parts", [])}
    covered = {n for item in evidence for n in item["parts"]}
    passed = bool(evidence) and required.issubset(covered)
    reason = "引用缺失、歧义或未覆盖全部子问题" if not passed else ""
    issue = "verification_failed" if passed else "invalid_citations"
    usage = {"prompt": 0, "completion": 0}
    checked = 0
    declined = []
    if passed:
        context = "\n\n".join(f"[{e['number']}] 来源：{e['file']}\n{e['text']}" for e in evidence)
        last = (state.get("history") or [{}])[-1]
        focused = (
            run_config.brief_verification and last.get("node") == "generate" and last.get("focused")
        )
        if focused:
            context = focused_context(evidence)
        prompt = render(
            load_prompt(
                "verify_focused"
                if focused
                else "verify_brief"
                if run_config.brief_verification
                else "verify",
                run_config.prompt_version,
            ),
            question=question,
            answer=answer,
            citations=str(state.get("citations") or []),
            context=context,
        )
        raw = ""
        try:
            if focused and "windows" in last:
                ref_answer, refs, marked = render_selection(
                    state, last["windows"], expanded=last.get("expanded") is True
                )
                if ref_answer != answer or refs != state["citations"]:
                    raise ValueError("Changed excerpt")
                prompt = render(
                    load_prompt("judge_excerpts", run_config.prompt_version),
                    question=question,
                    context=marked,
                )
                raw = llm.judge_excerpts(prompt, len(refs))
                if not isinstance(raw, str):
                    raw = ""
                votes = json.loads(raw)
                valid_votes = (
                    isinstance(votes, list)
                    and len(votes) == len(refs)
                    and all(type(v) is bool for v in votes)
                )
                passed = valid_votes and all(votes)
                if valid_votes:
                    declined = [n for n, vote in enumerate(votes, 1) if not vote]
                reason = "摘答逐问核验通过" if passed else "摘答未覆盖原问或证据不足"
            else:
                raw = llm(prompt) or ""
                payload = parse_json_object(raw)
                passed = payload.get("pass") is True
                reason = str(payload.get("reason") or "")
        except Exception as exc:
            logger.warning("verify llm failed, treat as not passed", error=repr(exc))
            passed = False
            reason = "verify failed"
            issue = "model_error"
        usage = token_usage(prompt, raw)
        checked = 1
    elapsed = int((time.perf_counter() - started) * 1000)
    if passed:
        logger.info(
            "node done", elapsed_ms=elapsed, token_usage=usage, passed=True, checked=checked
        )
        return {
            "verify_passed": True,
            "verify_reason": reason,
            "route": "done",
            "history": [history_entry("verify", elapsed, usage, passed=True, checked=checked)],
        }

    if retry_count < MAX_RETRY:
        logger.info(
            "node done",
            elapsed_ms=elapsed,
            token_usage=usage,
            retry=True,
            issue=issue,
            declined=declined,
        )
        return {
            "verify_passed": False,
            "verify_reason": reason,
            "retry_count": retry_count + 1,
            "route": "retry",
            "history": [
                history_entry("verify", elapsed, usage, retry=True, issue=issue, declined=declined)
            ],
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
        "history": [history_entry("verify", elapsed, usage, degraded=True, issue=issue)],
    }
