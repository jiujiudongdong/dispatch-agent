"""节点公共工具：日志、JSON 解析、token 估算、文档序列化、历史条目。"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from typing import Any

from agentkit.common.config import RunConfig
from agentkit.common.result import RetrievalResult
from agentkit.common.trace import TraceLogger
from agentkit.data_platform.chunker import count_tokens

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def node_logger(state: dict, node: str, config: RunConfig) -> TraceLogger:
    """节点入口日志器：trace_id 优先取 state，其次取 config。"""
    return TraceLogger(trace_id=state.get("trace_id") or config.trace_id, node=node)


def parse_json_object(text: str) -> dict[str, Any]:
    """从 LLM 输出中提取第一个 JSON 对象；失败返回空 dict。"""
    if not text:
        return {}
    match = _JSON_RE.search(text)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def token_usage(prompt: str, completion: str) -> dict[str, int]:
    return {"prompt": count_tokens(prompt), "completion": count_tokens(completion)}


def history_entry(
    node: str,
    elapsed_ms: int,
    usage: dict[str, int] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "node": node,
        "elapsed_ms": elapsed_ms,
        "token_usage": usage or {},
    }
    entry.update(extra)
    return entry


def docs_to_state(docs: list[RetrievalResult]) -> list[dict[str, Any]]:
    return [asdict(d) for d in docs]


def evidence_for(docs, citations):
    """Only unique references among the five blocks visible to the model are usable."""
    matches = []
    for citation in citations:
        candidates = []
        for pos, doc in enumerate(docs[:5], 1):
            meta = doc.get("metadata") or {}
            aliases = [
                f"[{pos}]",
                str(pos),
                doc.get("doc_id"),
                meta.get("file"),
                *(meta.get("nums") or []),
            ]
            if citation and citation in aliases:
                candidates.append(
                    {
                        "number": pos,
                        "file": meta.get("file"),
                        "chunk": doc.get("doc_id"),
                        "clause": meta.get("clause"),
                        "page": meta.get("page"),
                        "block": meta.get("block"),
                        "version": meta.get("index_version"),
                        "parts": meta.get("parts", []),
                        "text": doc["content"],
                    }
                )
        if len(candidates) != 1:
            return []
        if candidates[0] not in matches:
            matches.append(candidates[0])
    return matches


def context_from_docs(docs: list[dict[str, Any]], limit: int = 5) -> str:
    """把召回文档拼成带来源标注的上下文。"""
    parts = []
    for idx, doc in enumerate(docs[:limit], 1):
        meta = doc.get("metadata") or {}
        source = meta.get("file") or doc.get("doc_id") or f"doc{idx}"
        parts.append(f"[{idx}] 来源：{source}\n{doc.get('content', '')}")
    return "\n\n".join(parts)


def citations_text(docs: list[dict[str, Any]], limit: int = 3) -> str:
    """仅返回引用原文（自检两次失败后的降级答案）。"""
    parts: list[str] = []
    for doc in docs[:limit]:
        content = (doc.get("content") or "").strip()
        if content:
            parts.append(content)
    return "\n".join(parts)


def support_spans(text):
    """Source-only choices keep quotation spelling out of the generative task."""
    sentences = re.split(r"(?<=[。！？；])", text)
    return [
        sentence[start : start + 160]
        for sentence in sentences
        for start in range(0, len(sentence), 160)
        if sentence[start : start + 160].strip()
    ][:48]


def focused_context(evidence):
    """Identical ordered evidence for local prefix reuse, rebuilt from each node's inputs."""
    blocks = []
    for item in sorted(evidence, key=lambda e: e["number"]):
        n = item["number"]
        text = item["text"]
        # Neutralize embedded routing tokens before the trusted task marker.
        text = re.sub(r"\[(intent|answer_batch|answer|verify|rewrite)\]", r"［\1］", text)
        numbered = [f"{n}.{k} {span}" for k, span in enumerate(support_spans(text), 1)]
        blocks.append(f"[{n}]\n" + "\n".join(numbered))
    return "\n\n".join(blocks)
