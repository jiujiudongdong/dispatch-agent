"""generate 节点：调 answer.md 生成答案与引用；失败置 route=fallback。"""

from __future__ import annotations

import json
import re
import time

from agentkit.common.config import RunConfig
from agentkit.data_platform.chunker import extract_nums
from app.llm import LLM
from app.nodes.common import (
    context_from_docs,
    evidence_for,
    focused_context,
    history_entry,
    node_logger,
    parse_json_object,
    support_spans,
    token_usage,
)
from app.nodes.excerpts import draft
from app.prompts.loader import load_prompt, render


def generate_node(state: dict, *, llm: LLM, run_config: RunConfig) -> dict:
    """Answer each planned part with only its own sources, then verify as a whole."""
    if excerpt := draft(state, run_config, llm):
        return excerpt
    parts = state.get("query_parts") or []
    if len(parts) <= 1:
        return _single(state, llm=llm, run_config=run_config)
    if (
        run_config.batch_generation
        and run_config.structured_output
        and callable(getattr(llm, "answer_many", None))
    ):
        return _batch(state, llm=llm, run_config=run_config)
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
    docs = (state.get("docs") or [])[:5]
    context = context_from_docs(docs)

    prompt = render(
        load_prompt("answer", run_config.prompt_version),
        question=question,
        context=context,
        allowed=json.dumps([f"[{i}]" for i in range(1, len(docs) + 1)]),
        attempt=str(1 + int(state.get("retry_count") or 0)),
    )
    raw = ""
    try:
        generate = getattr(llm, "answer_one", None)
        raw = (generate(prompt, len(docs)) if callable(generate) else llm(prompt)) or ""
    except Exception as exc:  # noqa: BLE001 - 生成失败走 fallback，不抛 500
        logger.error("generate failed, route fallback", error=repr(exc))
        usage = token_usage(prompt, "")
        elapsed = int((time.perf_counter() - started) * 1000)
        return {
            "answer": None,
            "citations": [],
            "route": "fallback",
            "history": [
                history_entry("generate", elapsed, usage, failed=True, issue="model_error")
            ],
        }

    payload = parse_json_object(raw)
    text = payload.get("answer")
    answer = text.strip() if isinstance(text, str) else ""
    refs = payload.get("citations")
    citations = refs if isinstance(refs, list) and all(isinstance(c, str) for c in refs) else []
    sources = evidence_for(docs, citations)
    visible = {f"[{item['number']}]" for item in sources}
    issue = ""
    if not answer:
        issue = "abstained" if text == "" and refs == [] else "invalid_response"
    elif not sources or any(label not in visible for label in re.findall(r"\[\d+\]", answer)):
        issue = "invalid_citations"
        citations = []
    route = "verify" if answer else "fallback"
    usage = token_usage(prompt, raw)
    elapsed = int((time.perf_counter() - started) * 1000)
    logger.info("node done", elapsed_ms=elapsed, token_usage=usage, route=route)
    return {
        "answer": answer or None,
        "citations": citations,
        "route": route,
        "history": [history_entry("generate", elapsed, usage, issue=issue)],
    }


def _batch(state: dict, *, llm, run_config: RunConfig) -> dict:
    logger = node_logger(state, "generate", run_config)
    logger.info("node start", batched=True)
    started = time.perf_counter()
    parts = state["query_parts"]
    docs = state.get("docs", [])[:5]
    tasks = [
        {
            "id": str(n),
            "question": part,
            "allowed_citations": [
                f"[{i}]"
                for i, doc in enumerate(docs, 1)
                if n in doc.get("metadata", {}).get("parts", [])
            ],
        }
        for n, part in enumerate(parts, 1)
    ]
    repair = bool(
        state.get("retry_count")
        and state.get("history")
        and state["history"][-1].get("issue") in {"verification_failed", "invalid_citations"}
        and any(h.get("focused") for h in state["history"])
    )
    focused = False
    if (
        run_config.compact_refs
        and run_config.local_retrieval
        and not run_config.quote_selection
        and (not state.get("retry_count") or repair)
        and callable(getattr(llm, "answer_by_span", None))
        and all(
            len(p) <= 64
            and not extract_nums(p.upper())
            and not re.search(
                r"对比|比较|分别|异同|综合|所有|各自|汇总|列举|区别|差异|共同点|各版本|逐一", p
            )
            for p in parts
        )
        and any(len(t["allowed_citations"]) > 1 for t in tasks)
    ):
        primary = [
            [
                f"[{i}]"
                for i, doc in enumerate(docs, 1)
                if n in doc["metadata"].get("primary_parts", [])
                and f"[{i}]" in task["allowed_citations"]
            ]
            for n, task in enumerate(tasks, 1)
        ]
        if (
            all("".join(support_spans(d["content"])).strip() == d["content"].strip() for d in docs)
            and all(len(labels) == 1 for labels in primary)
            and len({labels[0] for labels in primary}) == len(tasks)
        ):
            focused = True
            for task, labels in zip(tasks, primary, strict=True):
                task["allowed_citations"] = labels
    allowed = {task["id"]: task["allowed_citations"] for task in tasks}
    spans = {
        f"{n}.{k}": {"citation": f"[{n}]", "text": text}
        for n, doc in enumerate(docs, 1)
        for k, text in enumerate(support_spans(doc["content"]), 1)
    }
    support_choices = {
        ident: [key for key, span in spans.items() if span["citation"] in labels]
        for ident, labels in allowed.items()
    }
    context = "\n\n".join(
        f"[{n}] 来源：{doc.get('metadata', {}).get('file') or doc.get('doc_id')}\n"
        + "\n".join(
            f"片段 {key}: {span['text']}"
            for key, span in spans.items()
            if span["citation"] == f"[{n}]"
        )
        for n, doc in enumerate(docs, 1)
        if not focused or any(f"[{n}]" in labels for labels in allowed.values())
    )
    if state.get("retry_count"):
        for task in tasks:
            task["retry"] = True
    compact = (
        run_config.compact_refs
        and (not state.get("retry_count") or (focused and repair))
        and callable(getattr(llm, "answer_by_span", None))
        and all(len(labels) == 1 for labels in allowed.values())
    )
    quote = (
        run_config.quote_selection
        and not state.get("retry_count")
        and callable(getattr(llm, "select_quotes", None))
        and any(len(labels) > 1 for labels in allowed.values())
    )
    extractive = (
        focused
        and run_config.extractive_first
        and not state.get("retry_count")
        and callable(getattr(llm, "select_anchor", None))
        and all(
            len(spans[key]["text"].strip()) <= 95 for ids in support_choices.values() for key in ids
        )
    )
    template = "answer_quotes" if quote else "answer_span" if compact else "answer_batch"
    if focused:
        template = "select_focused" if extractive else "answer_focused"
        context = focused_context(
            [
                {"number": n, "text": doc["content"]}
                for n, doc in enumerate(docs, 1)
                if any(f"[{n}]" in labels for labels in allowed.values())
            ]
        )
    prompt = render(
        load_prompt(template, run_config.prompt_version),
        context=context,
        tasks=(
            "\n".join(f"{t['id']} 用{t['allowed_citations'][0]}回答 {t['question']}" for t in tasks)
            if focused
            else json.dumps(tasks, ensure_ascii=False)
        ),
    )
    if focused and repair:
        # Never inject a free-text judge explanation back as possible evidence.
        prompt += "\n\n" + load_prompt("repair_focused", run_config.prompt_version).body
    elif state.get("retry_count"):
        prompt += "\n\n" + load_prompt("answer_retry", run_config.prompt_version).body
    raw = ""
    answers, refs = [], []
    failed = False
    issue = "invalid_response"
    try:
        if not 2 <= len(parts) <= 5 or any(not labels for labels in allowed.values()):
            raise ValueError("Missing per-question evidence")
        issue = "model_error"
        if extractive:
            # The model must explicitly select from this subquestion's allowed
            # sentences. A local ordinal is never a document number.
            ordinals = {
                ident: {key.split(".")[1]: key for key in ids}
                for ident, ids in support_choices.items()
            }
            raw = llm.select_anchor(prompt, {ident: list(opts) for ident, opts in ordinals.items()})
        elif quote:
            raw = llm.select_quotes(prompt, support_choices)
        elif compact:
            raw = llm.answer_by_span(prompt, support_choices)
        else:
            raw = llm.answer_many(prompt, allowed, support_choices=support_choices)
        issue = "invalid_response"
        payload = parse_json_object(raw)
        if not isinstance(payload, dict) or set(payload) != set(allowed):
            raise ValueError("Incomplete or unexpected tasks")
        for ident, labels in allowed.items():
            issue = "invalid_response"
            item = payload[ident]
            if extractive:
                issue = "invalid_citations"
                options = ordinals[ident]
                if not isinstance(item, str) or item not in options:
                    raise ValueError("Missing or unsupported selection")
                selected = contextual_window(options, item, spans)
                item = {
                    "ref": options[item],
                    "answer": "案例原文摘答\n"
                    + "\n".join("「" + spans[key]["text"].strip() + "」" for key in selected),
                }
            if quote:
                issue = "invalid_citations"
                if (
                    not isinstance(item, list)
                    or not 1 <= len(item) <= 3
                    or any(
                        not isinstance(ref, str) or ref not in support_choices[ident]
                        for ref in item
                    )
                ):
                    raise ValueError("Missing or unsupported quote")
                selected = list(dict.fromkeys(item))
                item = {
                    "support": selected[0],
                    "citations": [spans[key]["citation"] for key in selected],
                    "answer": "\n".join(
                        f"原文 {spans[key]['citation']}「{spans[key]['text'].strip()}」"
                        for key in selected
                    ),
                }
            if compact:
                if not isinstance(item, dict) or set(item) != {"ref", "answer"}:
                    raise ValueError("Malformed span response")
                ref = item["ref"]
                if ref == "" and item["answer"] == "":
                    issue = "abstained"
                    raise ValueError("Insufficient evidence")
                issue = "invalid_citations"
                if not isinstance(ref, str) or ref not in support_choices[ident]:
                    raise ValueError("No allowed span citation")
                item = {
                    "support": ref,
                    "answer": item["answer"],
                    "citations": [spans[ref]["citation"]],
                }
            if not isinstance(item, dict) or set(item) != {"support", "answer", "citations"}:
                raise ValueError("Malformed task answer")
            answer, citations = item["answer"], item["citations"]
            support = item["support"]
            if answer == "" and citations == []:
                issue = "abstained"
                raise ValueError("Task has insufficient support")
            if not isinstance(answer, str) or not answer.strip() or len(answer) > 320:
                raise ValueError("Invalid task answer")
            issue = "invalid_citations"
            if (
                not isinstance(citations, list)
                or not citations
                or any(not isinstance(label, str) or label not in labels for label in citations)
                or any(label not in citations for label in re.findall(r"\[\d+\]", answer))
            ):
                raise ValueError("Unsupported answer or reference")
            if (
                not isinstance(support, str)
                or support not in support_choices[ident]
                or spans[support]["citation"] not in citations
            ):
                raise ValueError("Supporting span is not in this task's cited original")
            citations = list(dict.fromkeys(citations))
            refs.extend(citations)
            answers.append(f"问题 {ident} {' '.join(citations)}\n{answer.strip()}")
    except Exception as exc:
        failed = True
        logger.warning(
            "batch generation rejected",
            error=str(exc) if isinstance(exc, ValueError) else type(exc).__name__,
        )
    elapsed = int((time.perf_counter() - started) * 1000)
    logger.info("node done", elapsed_ms=elapsed, batched=True, parts=len(parts), failed=failed)
    return {
        "answer": None if failed else "\n\n".join(answers),
        "citations": [] if failed else list(dict.fromkeys(refs)),
        "route": "fallback" if failed else "verify",
        "history": [
            history_entry(
                "generate",
                elapsed,
                token_usage(prompt, raw),
                batched=True,
                focused=focused,
                extractive=extractive,
                parts=len(parts),
                failed=failed,
                issue=issue if failed else "",
            )
        ],
    }


def contextual_window(options, anchor, spans):
    """Expand a selected sentence within its authorized source, preserving order."""
    keys = list(options.values())
    center = keys.index(options[anchor])
    # Heading-like fragments need the following explanation. Prefer the surrounding
    # condition and remedy over repeating an identifier when the anchor is in the body.
    start = max(0, center - 1)
    first = spans[keys[0]]["text"].strip()
    if len(keys) > 3 and len(first) < 32 and re.match(r"^[A-Za-z]+\d+\s", first):
        if center == 0:
            return keys[:3]
        start = max(1, start)
    start = min(start, max(0, len(keys) - 3))
    return keys[start : start + 3]
