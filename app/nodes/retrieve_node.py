"""retrieve 节点：调数据中台 retriever；返回空则置 route=fallback。"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from agentkit.common.config import RunConfig
from agentkit.common.result import RetrievalResult
from agentkit.risk_platform import check_text
from app.nodes.common import context_from_docs, docs_to_state, history_entry, node_logger

Retriever = Callable[..., list[RetrievalResult]]


def retrieve_node(
    state: dict,
    *,
    run_config: RunConfig,
    retriever: Retriever | None = None,
) -> dict:
    """执行混合召回。只返回增量字段。"""
    logger = node_logger(state, "retrieve", run_config)
    logger.info("node start")
    started = time.perf_counter()
    query = state.get("rewritten") or state.get("question", "")
    if run_config.local_retrieval:
        query = state.get("question") or query
    tenant: str = state.get("tenant") or "default"

    docs: list[RetrievalResult] = []
    issue = ""
    try:
        fn: Retriever = retriever
        if fn is None:
            from agentkit.data_platform.local_search import LocalSearch
            from agentkit.data_platform.retriever import retrieve as default_retrieve

            fn = LocalSearch() if run_config.local_retrieval else default_retrieve
        docs = fn(query, run_config, tenant=tenant)
    except Exception as exc:  # noqa: BLE001 - 检索失败按空召回处理，走 fallback
        logger.error("retrieve failed, route fallback", error=repr(exc))
        docs = []
        issue = "retrieval_error"

    docs_state: list[dict[str, Any]] = docs_to_state(docs)
    check_text(context_from_docs(docs_state, limit=len(docs_state)))
    route = "generate" if docs_state else "fallback"

    elapsed = int((time.perf_counter() - started) * 1000)
    logger.info("node done", elapsed_ms=elapsed, retrieved=len(docs_state), route=route)
    return {
        "docs": docs_state,
        **({"query_parts": list(getattr(fn, "parts", []))} if run_config.local_retrieval else {}),
        "route": route,
        "history": [
            history_entry("retrieve", elapsed, None, retrieved=len(docs_state), issue=issue)
        ],
    }
