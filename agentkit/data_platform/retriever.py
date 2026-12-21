"""混合召回：向量 TopK + 文号/编号精确匹配，RRF 融合。

规则（见 docs/TRAE_TASKS.md 第 3 段）：
- 混合召回 = 向量召回 + 文号/编号精确匹配召回；排序用 RRF（k=60）融合
- 支持标签前置过滤（level / industry / type / time 等 payload 字段）
- 多租户隔离：tenant 过滤为强制条件，跨租户不得召回
- 返回 RetrievalResult 列表，score 统一 0~1；
  最高分低于 RunConfig.threshold 时返回空列表（no_match，禁止硬答）
- 默认按 active index_version 过滤；未激活任何版本时不过滤（离线调试场景）
- 异常不吞：先记 trace_id 与原始异常，再抛 RetrievalError
"""

from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

from agentkit.common.config import RunConfig
from agentkit.common.errors import RetrievalError
from agentkit.common.result import RetrievalResult
from agentkit.common.trace import TraceLogger
from agentkit.data_platform.chunker import extract_nums
from agentkit.data_platform.indexer import COLLECTION_NAME, Embedder, OllamaEmbedder
from agentkit.data_platform.version import active_version

# RRF 融合常数
RRF_K = 60
# 纯关键词命中（不在向量候选内）的基准分：编号精确匹配是高置信信号
KEYWORD_ONLY_SCORE = 0.6


def retrieve(
    query: str,
    config: RunConfig,
    *,
    tenant: str = "default",
    embedder: Embedder | None = None,
    client: QdrantClient | None = None,
    collection_name: str = COLLECTION_NAME,
    index_version: str | None = None,
    filters: dict[str, str] | None = None,
) -> list[RetrievalResult]:
    """混合召回。无命中或最高分低于阈值时返回空列表。"""
    logger = TraceLogger(trace_id=config.trace_id, node="retriever")
    qdrant = client or QdrantClient(path=config.qdrant_path)

    try:
        if not qdrant.collection_exists(collection_name):
            logger.info("collection not found, no_match", collection=collection_name)
            return []

        version = index_version or active_version(config)
        must = [FieldCondition(key="tenant", match=MatchValue(value=tenant))]
        if version:
            must.append(FieldCondition(key="index_version", match=MatchValue(value=version)))
        for key, value in (filters or {}).items():
            must.append(FieldCondition(key=key, match=MatchValue(value=value)))
        query_filter = Filter(must=must)

        embed_fn = embedder or OllamaEmbedder(config)
        query_vector = embed_fn([query])[0]
        response = qdrant.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=max(1, config.top_k),
            with_payload=True,
        )
        hits = response.points

        # 关键词召回：查询中的文号/编号与 payload.nums 精确匹配
        nums = extract_nums(query)
        keyword_hits = []
        if nums:
            keyword_hits, _ = qdrant.scroll(
                collection_name=collection_name,
                scroll_filter=Filter(
                    must=[
                        *must,
                        FieldCondition(key="nums", match=MatchAny(any=nums)),
                    ]
                ),
                limit=max(1, config.top_k),
                with_payload=True,
            )

        # RRF 融合排序；base score 取向量余弦（关键词-only 命中有固定基准分）
        rrf: dict[str, float] = {}
        base: dict[str, float] = {}
        payloads: dict[str, dict] = {}
        for rank, hit in enumerate(hits):
            payload = hit.payload or {}
            cid = payload.get("chunk_id")
            if not cid:
                continue
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
            base[cid] = max(base.get(cid, 0.0), min(1.0, max(0.0, float(hit.score))))
            payloads[cid] = payload
        for rank, point in enumerate(keyword_hits):
            payload = point.payload or {}
            cid = payload.get("chunk_id")
            if not cid:
                continue
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
            base.setdefault(cid, KEYWORD_ONLY_SCORE)
            payloads.setdefault(cid, payload)

        if not rrf:
            logger.info("no_match", reason="no candidates")
            return []

        ordered = sorted(rrf, key=lambda cid: (rrf[cid], base[cid]), reverse=True)
        results = [
            RetrievalResult(
                content=payloads[cid].get("text", ""),
                score=round(base[cid], 4),
                doc_id=cid,
                metadata=dict(payloads[cid], rrf=round(rrf[cid], 6)),
            )
            for cid in ordered
        ]

        best = max(r.score for r in results)
        if best < config.threshold:
            logger.info(
                "no_match",
                reason="below threshold",
                best=best,
                threshold=config.threshold,
            )
            return []

        logger.info(
            "retrieve done",
            returned=min(len(results), max(1, config.top_k)),
            best=best,
            tenant=tenant,
            index_version=version,
        )
        return results[: max(1, config.top_k)]
    except Exception as exc:  # noqa: BLE001 - 统一转换为业务异常
        logger.error("retrieve failed", error=repr(exc))
        raise RetrievalError("检索失败", trace_id=logger.trace_id, cause=exc) from exc
    finally:
        if client is None:
            qdrant.close()
