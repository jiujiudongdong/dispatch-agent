"""Rank contiguous passages cheaply and reconstruct exactly what the judge will see."""

import math
import re
from time import perf_counter

from agentkit.data_platform.chunker import extract_nums
from agentkit.data_platform.local_search import rerank
from app.nodes.common import history_entry, support_spans

MULTI_SOURCE = re.compile(
    r"对比|比较|分别|异同|综合|所有|各自|汇总|列举|区别|差异|共同点|各版本|逐一|全部|梳理"
)


# Applicability decisions can require relating a case to a rule. If a direct
# excerpt failed, use the synthesis retry instead of just quoting a longer block.
APPLICABILITY = re.compile(r"适用|依据哪|按哪|依照哪|判定|判断|是否符合|能否认定|如何区分")


def _sentences(text):
    pieces = support_spans(text)
    if (
        not pieces
        or len(pieces) > 10
        or "".join(pieces).strip() != text.strip()
        or any(len(s) > 100 for s in pieces)
        or re.search(r"\[\d+\]|\n问题 \d+ |[★☆]", text)
    ):
        return []
    return [s.strip() for s in pieces]


def _window(question, sentences):
    width = min(3, len(sentences))
    starts = list(range(len(sentences) - width + 1))
    if len(starts) == 1:
        return starts[0]
    candidates = ["".join(sentences[s : s + width]) for s in starts]
    logits = rerank(question, candidates)
    if len(logits) != len(starts) or not all(math.isfinite(value) for value in logits):
        raise ValueError("Invalid rerank response")

    # Prefer a passage explaining the observation to a repetition of the question.
    def rank(i):
        text = candidates[i]
        conclusion = bool(
            re.search(
                "原因|条件|因此|实际|发现|要求|需要|核对|确认|操作步骤|应当|并非|结果|修复", text
            )
        )
        # Keep a short identifier-bearing first sentence eligible: it may contain
        # the actual instruction or a constraint, not just a section label.
        return logits[i] + 0.6 * conclusion

    return starts[max(range(len(starts)), key=rank)]


def _end(sentences, start):
    stop = min(len(sentences), start + 3)
    # Include adjacent caveats in the displayed excerpt and in the judge's
    # marked window. Skip none of the original sentences in between.
    for idx in range(stop, min(len(sentences), stop + 2)):
        if re.search(
            r"除非|例外|但[是若]|仅当|否则|并非|实际[上为]|不得|不承诺|前提|尚需|限制条件",
            sentences[idx],
        ):
            stop = idx + 1
    return stop


def render_selection(state, selections, *, expanded=False):
    """Reject changed, out-of-range or cross-question references before review."""
    parts = state["query_parts"]
    docs = state["docs"][:5]
    if not parts or len(selections) != len(parts):
        raise ValueError("Incomplete selection")
    answers, refs, context = [], [], []
    for n, (part, (number, start)) in enumerate(zip(parts, selections, strict=True), 1):
        if type(number) is not int or not 1 <= number <= len(docs):
            raise ValueError("Missing source")
        doc = docs[number - 1]
        meta = doc["metadata"]
        label = f"[{number}]"
        if (
            n not in meta.get("parts", [])
            or n not in meta.get("primary_parts", [])
            or label in refs
        ):
            raise ValueError("Invalid part assignment")
        sentences = _sentences(doc["content"])
        if not sentences or type(start) is not int or not 0 <= start <= max(0, len(sentences) - 3):
            raise ValueError("Invalid excerpt")
        stop = _end(sentences, start)
        if expanded:
            # Retry with the complete, bounded source only when the first
            # window was incomplete. The same judge must review all parts.
            if len(sentences) > 8 or sum(map(len, sentences)) > 260:
                raise ValueError("Source too long for full quotation")
            start, stop = 0, len(sentences)
        text = "\n".join("「" + s + "」" for s in sentences[start:stop])
        answers.append(f"问题 {n} {label}\n案例原文摘答\n{text}")
        refs.append(label)
        marked = "\n".join(("★" if start <= i < stop else "☆") + s for i, s in enumerate(sentences))
        context.append(f"子问 {n} {part}\n来源{label}\n{marked}")
    return "\n\n".join(answers), refs, "\n\n".join(context)


def draft(state, config, llm):
    parts = state.get("query_parts") or []
    docs = (state.get("docs") or [])[:5]
    history = state.get("history") or []
    retry = bool(state.get("retry_count"))
    expanded = bool(
        retry
        and len(parts) > 1
        and not any(APPLICABILITY.search(part) for part in parts)
        and len(history) >= 2
        and history[-1].get("node") == "verify"
        and history[-1].get("issue") == "verification_failed"
        and history[-1].get("declined")
        and history[-2].get("node") == "generate"
        and history[-2].get("windows")
    )
    if not (
        config.ranked_excerpts
        and config.local_retrieval
        and config.extractive_first
        and config.structured_output
        and config.brief_verification
        and not config.quote_selection
        and (not retry or expanded)
        and 1 <= len(parts) <= 5
        and docs
        and callable(getattr(llm, "judge_excerpts", None))
    ):
        return None
    if any(len(p) > 64 or MULTI_SOURCE.search(p) or extract_nums(p.upper()) for p in parts):
        return None
    started = perf_counter()
    plan = []
    for n in range(1, len(parts) + 1):
        sources = [
            i for i, d in enumerate(docs, 1) if n in d.get("metadata", {}).get("primary_parts", [])
        ]
        if len(sources) != 1:
            return None
        number = sources[0]
        sentences = _sentences(docs[number - 1]["content"])
        if not sentences or any(number == s[0] for s in plan):
            return None
        plan.append((number, sentences))
    if (
        sum(len(s.encode()) for _, ss in plan for s in ss) > 2400
        or len(state.get("question", "").encode()) > 450
    ):
        return None
    try:
        if expanded:
            selection = history[-2]["windows"]
            original, refs, _ = render_selection(state, selection)
            if original != state.get("answer") or refs != state.get("citations"):
                return None
            # When a rejected part already showed its full passage, adding text
            # to a different answer cannot fix it. Use the regular synthesis retry.
            for rejected in history[-1]["declined"]:
                _, sentences = plan[rejected - 1]
                _, start = selection[rejected - 1]
                if start == 0 and _end(sentences, start) == len(sentences):
                    return None
            answer, refs, _ = render_selection(state, selection, expanded=True)
            if answer == original:
                return None
        else:
            selection = [
                (num, _window(part, ss)) for part, (num, ss) in zip(parts, plan, strict=True)
            ]
            answer, refs, _ = render_selection(state, selection)
    except Exception:
        # The regular generation path retains its own checks and retry budget.
        return None
    return {
        "answer": answer,
        "citations": refs,
        "route": "verify",
        "history": [
            history_entry(
                "generate",
                int((perf_counter() - started) * 1000),
                {"prompt": 0, "completion": 0},
                focused=True,
                extractive=True,
                windows=selection,
                expanded=expanded,
                parts=len(parts),
                failed=False,
                issue="",
            )
        ],
    }
