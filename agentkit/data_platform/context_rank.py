"""Corpus-aware lexical context. No evaluation labels or document-specific rules."""

import math
import re
from pathlib import Path

from agentkit.data_platform.query_plan import grams


def use_recording_terms(freq, size, profile="auto"):
    """Only enable the recording-specific synonyms when the collection supports them."""
    if profile not in ("auto", "recording", "general"):
        raise ValueError("Unknown vocabulary profile")
    if profile != "auto":
        return profile == "recording"
    return any(
        freq.get(word, 0) >= max(1, math.ceil(size * 0.08))
        for word in ("录像", "录制", "拍摄", "音轨", "静帧")
    )


def identifiers(value):
    """Retain command flags, fields and English resource names without substring matching."""
    return {x.casefold() for x in re.findall(r"[a-zA-Z][a-zA-Z0-9_]{1,63}", value)}


def heading_terms(row):
    stem = Path(row.get("file") or "").stem
    clause = row.get("clause") or ""
    return set(grams(clause)) | set(grams(stem)) | identifiers(stem.replace("-", ""))


def concept_groups(part):
    """Question-side cues for finding the relevant sentence in a long passage."""
    defaults = r"没[有给写填设配]|未[设填配指]|不指定|默认|省略"
    return [
        re.compile(answer)
        for query, answer in [
            (defaults, r"默认|未指定|没有指定|不指定|省略|缺省"),
            (
                r"多少|多久|上限|最大|最小|限制|容量",
                r"\d+\s*(?:[KMGT]i?B|秒|分钟|小时|天|[%％])|不[可得]超过|最多|至少",
            ),
            (r"还能|能否|是否|可以|能不能", r"必须|唯一|不[能可需]|允许|没有|可以|只能"),
            (r"失败|出错|异常", r"失败|异常|重试|重新|重启|错误"),
            (r"没.*完|尚未|还在|同时|并[发行]", r"并发|重叠|没有.*完|未完成|同时"),
        ]
        if re.search(query, part)
    ]


def context_scores(part, rows, tokens, freq, candidates):
    """Find dense concentrations of rare words. The model still has to accept each hit."""
    terms = set(grams(part))
    names = identifiers(part)
    concepts = concept_groups(part)
    weights = {t: math.log((len(rows) + 1) / (1 + freq.get(t, 0))) for t in terms}
    phrases_in_query = set(re.findall(r"(?=([\u4e00-\u9fff]{4}))", part))
    values, windows = {}, {}
    for i in candidates:
        body = rows[i]["text"]
        overlap = terms.intersection(tokens[i])
        title = heading_terms(rows[i]).intersection(terms)
        # Adjacent matched bigrams preserve distinctive multi-character phrases.
        phrases = {p for p in phrases_in_query if p in body}
        score = min(sum(weights[t] for t in sorted(title)) * 0.13, 0.8)
        score += min(sum(weights[t] for t in sorted(names.intersection(overlap))) * 0.35, 1.4)
        score += min(1.1 * len(phrases), 3)
        if not overlap:
            values[i] = score
            continue
        pieces = re.split(r"(?<=[。！？；\n])", body)

        def relevance(s, overlap=overlap, phrases=phrases):
            return (
                sum(weights[t] for t in sorted(overlap.intersection(grams(s))))
                + 3 * sum(p in s for p in phrases)
                + 3 * sum(bool(pattern.search(s)) for pattern in concepts)
            )

        best = max(
            range(len(pieces)), key=lambda n, pieces=pieces, score_fn=relevance: score_fn(pieces[n])
        )
        focus = pieces[best]
        # Reward a passage which covers both an action and its object,
        # even when neither appears as an uninterrupted four-character phrase.
        score += min(2.0, 0.45 * len(overlap - names))
        score += 1.4 * sum(bool(pattern.search(focus)) for pattern in concepts)
        values[i] = score
        if len(body) < 105 or not focus.strip():
            continue
        # Give the cross-encoder a continuous passage containing the strongest
        # sentence even if it was beyond its token limit. Never change the citation.
        before = pieces[best - 1] if best > 0 else ""
        after = pieces[best + 1] if best + 1 < len(pieces) else ""
        window = (before if len(before) <= 84 else "") + focus + (after if len(after) <= 84 else "")
        if window.strip() and window != body:
            windows[i] = window
    return values, windows
