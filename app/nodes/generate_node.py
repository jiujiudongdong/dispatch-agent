"""generate 节点：调 answer.md 生成答案与引用；失败置 route=fallback。"""

from __future__ import annotations

import re
import time

from agentkit.common.config import RunConfig
from app.llm import LLM
from app.nodes.common import (
    context_from_docs,
    evidence_for,
    history_entry,
    node_logger,
    parse_json_object,
    token_usage,
)
from app.prompts.loader import load_prompt, render


def generate_node(state: dict, *, llm: LLM, run_config: RunConfig) -> dict:
    """Answer each planned part with only its own sources, then verify as a whole."""
    parts = state.get("query_parts") or []
    if len(parts) <= 1:
        return _single(state, llm=llm, run_config=run_config)
    docs = state.get("docs", [])[:5]
    history = []
    answers = []
    references = []
    for n, part in enumerate(parts, 1):
        indices = [i for i, doc in enumerate(docs) if n in doc["metadata"].get("parts", [])]
        local = [docs[i] for i in indices]
        if not local:
            break
        step = _single({**state, "question": part, "docs": local}, llm=llm, run_config=run_config)
        history.extend({**entry, "part": n} for entry in step["history"])
        sources = evidence_for(local, step["citations"])
        if not step["answer"] or not sources:
            break
        # Each prompt numbers its own passages from one. Never expose a local
        # number as a global citation or infer a source if the model omitted it.
        labels = [f"[{indices[s['number'] - 1] + 1}]" for s in sources]
        local_labels = {
            f"[{src['number']}]": label for src, label in zip(sources, labels, strict=True)
        }
        inline = re.findall(r"\[\d+\]", step["answer"])
        if any(label not in local_labels for label in inline):
            break
        answer = re.sub(r"\[\d+\]", lambda m, mapping=local_labels: mapping[m[0]], step["answer"])
        references.extend(labels)
        answers.append(f"问题 {n} {' '.join(labels)}\n{answer}")
    if len(answers) != len(parts):
        return {"answer": None, "citations": [], "route": "fallback", "history": history}
    return {
        "answer": "\n\n".join(answers),
        "citations": list(dict.fromkeys(references)),
        "route": "verify",
        "history": history,
    }


def _single(state: dict, *, llm: LLM, run_config: RunConfig) -> dict:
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
