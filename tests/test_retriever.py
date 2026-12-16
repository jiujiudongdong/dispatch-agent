"""retriever 单元测试：Fake embedder + 内存 QdrantClient，不连外部服务。"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from qdrant_client import QdrantClient

from agentkit.common.config import RunConfig
from agentkit.common.errors import RetrievalError
from agentkit.data_platform.chunker import Chunk
from agentkit.data_platform.indexer import build_index
from agentkit.data_platform.retriever import retrieve
from agentkit.data_platform.tagger import TaggedChunk, Tags
from agentkit.data_platform.version import (
    activate_version,
    register_version,
    rollback_version,
)


def _embedder(texts: list[str]) -> list[list[float]]:
    """确定性向量：含"近"字 -> [1,0,0]，否则 [0,1,0]。"""
    return [[1.0, 0.0, 0.0] if "近" in t else [0.0, 1.0, 0.0] for t in texts]


def _tagged(
    chunk_id: str,
    text: str,
    *,
    nums: list[str] | None = None,
    level: str = "other",
) -> TaggedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        parent_id="doc:p0",
        file="合成规范.docx",
        clause="第一条 基本要求",
        text=text,
        nums=nums or [],
    )
    tags = Tags(level=level, industry="other", time="other", type="other", nums=list(nums or []))
    return TaggedChunk(chunk=chunk, tags=tags)


def _cfg(tmp_path, **kwargs) -> RunConfig:
    return RunConfig(sqlite_path=str(tmp_path / "retrieve.db"), **kwargs)


def _index(client: QdrantClient, chunks: list[TaggedChunk], config: RunConfig, version: str):
    return build_index(
        chunks,
        config,
        version,
        embedder=_embedder,
        client=client,
    )


def test_number_exact_recall(tmp_path):
    client = QdrantClient(":memory:")
    cfg = _cfg(tmp_path)
    _index(
        client,
        [
            _tagged("doc:p0:c0", "近邻且编号 GB/T 19001-2016。", nums=["GB/T 19001-2016"]),
            _tagged("doc:p0:c1", "无关的示例内容。"),
        ],
        cfg,
        "v1",
    )
    results = retrieve("GB/T 19001-2016", cfg, embedder=_embedder, client=client)
    assert results
    assert results[0].doc_id == "doc:p0:c0"
    assert all(0.0 <= r.score <= 1.0 for r in results)


def test_threshold_099_returns_empty(tmp_path):
    client = QdrantClient(":memory:")
    cfg = _cfg(tmp_path, threshold=0.99)
    _index(
        client,
        [_tagged("doc:p0:c0", "近邻且编号 GB/T 19001-2016。", nums=["GB/T 19001-2016"])],
        cfg,
        "v1",
    )
    assert retrieve("GB/T 19001-2016", cfg, embedder=_embedder, client=client) == []


def test_tenant_isolation(tmp_path):
    client = QdrantClient(":memory:")
    cfg = _cfg(tmp_path)
    build_index(
        [_tagged("doc:p0:c0", "近邻租户甲内容。")],
        cfg,
        "v1",
        tenant="tenant_a",
        embedder=_embedder,
        client=client,
    )
    assert retrieve("近邻查询", cfg, tenant="tenant_b", embedder=_embedder, client=client) == []
    assert retrieve("近邻查询", cfg, tenant="tenant_a", embedder=_embedder, client=client)


def test_label_prefilter(tmp_path):
    client = QdrantClient(":memory:")
    cfg = _cfg(tmp_path)
    _index(
        client,
        [
            _tagged("doc:p0:c0", "近邻电力内容。", level="power"),
            _tagged("doc:p0:c1", "近邻信息内容。", level="info"),
        ],
        cfg,
        "v1",
    )
    results = retrieve(
        "近邻查询", cfg, embedder=_embedder, client=client, filters={"level": "info"}
    )
    assert [r.doc_id for r in results] == ["doc:p0:c1"]


def test_version_switch_and_rollback(tmp_path):
    client = QdrantClient(":memory:")
    cfg = _cfg(tmp_path)
    base = datetime(2026, 1, 1, 10, 0, 0)

    build_index(
        [_tagged("doc:p0:c0", "近邻版本一内容。")],
        cfg,
        "v1",
        embedder=_embedder,
        client=client,
    )
    build_index(
        [_tagged("doc:p0:c0", "近邻版本二内容。")],
        cfg,
        "v2",
        embedder=_embedder,
        client=client,
    )
    register_version("v1", cfg, now=base)
    register_version("v2", cfg, now=base + timedelta(seconds=1))

    activate_version("v1", cfg, now=base + timedelta(seconds=2))
    r1 = retrieve("近邻查询", cfg, embedder=_embedder, client=client)
    assert r1 and "版本一" in r1[0].content

    activate_version("v2", cfg, now=base + timedelta(seconds=3))
    r2 = retrieve("近邻查询", cfg, embedder=_embedder, client=client)
    assert r2 and "版本二" in r2[0].content

    rollback_version(cfg, now=base + timedelta(seconds=4))
    r3 = retrieve("近邻查询", cfg, embedder=_embedder, client=client)
    assert r3 and "版本一" in r3[0].content


def test_missing_collection_returns_empty(tmp_path):
    client = QdrantClient(":memory:")
    cfg = _cfg(tmp_path)
    assert retrieve("任意查询", cfg, embedder=_embedder, client=client) == []


def test_embedder_failure_wrapped(tmp_path):
    def bad_embedder(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("boom")

    client = QdrantClient(":memory:")
    cfg = _cfg(tmp_path)
    cfg.trace_id = "trace-ret-001"
    _index(client, [_tagged("doc:p0:c0", "近邻内容。")], cfg, "v1")

    with pytest.raises(RetrievalError) as ei:
        retrieve("近邻查询", cfg, embedder=bad_embedder, client=client)
    assert ei.value.trace_id == "trace-ret-001"


def test_rrf_prioritizes_dual_path_hit(tmp_path):
    """向量与关键词同时命中的文档应排在单路命中之前。"""
    client = QdrantClient(":memory:")
    cfg = _cfg(tmp_path)
    # c0 只被关键词命中；c1 只被向量命中；c2 两路都命中
    _index(
        client,
        [
            _tagged("doc:p0:c0", "编号文档 GB/T 19001-2016。", nums=["GB/T 19001-2016"]),
            _tagged("doc:p0:c1", "近邻文档。"),
            _tagged("doc:p0:c2", "近邻且编号 GB/T 19001-2016。", nums=["GB/T 19001-2016"]),
        ],
        cfg,
        "v1",
    )
    results = retrieve("近邻查询 GB/T 19001-2016", cfg, embedder=_embedder, client=client)
    assert results
    assert results[0].doc_id == "doc:p0:c2"
    assert "rrf" in results[0].metadata
