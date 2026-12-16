"""indexer 单元测试：Fake embedder + 内存 QdrantClient，不连任何外部服务。"""

from __future__ import annotations

import pytest
from qdrant_client import QdrantClient

from agentkit.common.config import RunConfig
from agentkit.common.errors import IndexBuildError
from agentkit.data_platform.chunker import Chunk
from agentkit.data_platform.indexer import COLLECTION_NAME, build_index
from agentkit.data_platform.tagger import TaggedChunk, Tags


def _tagged(
    chunk_id: str,
    text: str,
    *,
    parent_id: str | None = None,
    nums: list[str] | None = None,
    clause: str = "第一条 基本要求",
) -> TaggedChunk:
    chunk = Chunk(
        chunk_id=chunk_id,
        parent_id=parent_id,
        file="合成规范.docx",
        clause=clause,
        text=text,
        nums=nums or [],
    )
    tags = Tags(level="other", industry="other", time="other", type="other", nums=list(nums or []))
    return TaggedChunk(chunk=chunk, tags=tags)


def _fake_embedder(texts: list[str]) -> list[list[float]]:
    """确定性固定维度向量，与文本内容无关。"""
    return [[float(len(t) % 13), 0.1, 0.5] for t in texts]


def _chunks() -> list[TaggedChunk]:
    return [
        _tagged("doc:p0", "父块文本，仅作上下文。"),
        _tagged("doc:p0:c0", "子块文本一。", parent_id="doc:p0", nums=["GB/T 19001-2016"]),
        _tagged("doc:p0:c1", "子块文本二。", parent_id="doc:p0"),
        _tagged("doc:t0", "表格（文档内）：共 2 行 × 2 列。", parent_id=None),
    ]


def test_build_index_counts_and_batches():
    client = QdrantClient(":memory:")
    stats = build_index(
        _chunks(),
        RunConfig(embed_batch_size=2),
        "v20260101_1200",
        tenant="tenant_a",
        embedder=_fake_embedder,
        client=client,
    )
    assert stats.indexed == 3  # 2 子块 + 1 表格块
    assert stats.skipped == 1  # 1 父块
    assert stats.batches == 2  # 3 条 / 批量 2
    assert stats.dim == 3
    assert client.count(COLLECTION_NAME).count == 3


def test_payload_contains_required_fields():
    client = QdrantClient(":memory:")
    build_index(
        _chunks(),
        RunConfig(),
        "v20260101_1200",
        tenant="tenant_a",
        embedder=_fake_embedder,
        client=client,
    )
    points, _ = client.scroll(collection_name=COLLECTION_NAME, limit=10, with_payload=True)
    by_chunk = {p.payload["chunk_id"]: p.payload for p in points}

    payload = by_chunk["doc:p0:c0"]
    assert payload["tenant"] == "tenant_a"
    assert payload["index_version"] == "v20260101_1200"
    assert payload["nums"] == ["GB/T 19001-2016"]
    assert payload["parent_id"] == "doc:p0"
    assert payload["level"] == "other"
    assert "type" in payload

    table = by_chunk["doc:t0"]
    assert table["parent_id"] is None
    assert table["tenant"] == "tenant_a"


def test_batch_size_from_config():
    client = QdrantClient(":memory:")
    stats = build_index(
        _chunks(),
        RunConfig(embed_batch_size=1),
        "v1",
        embedder=_fake_embedder,
        client=client,
    )
    assert stats.batches == 3


def test_include_parents():
    client = QdrantClient(":memory:")
    stats = build_index(
        _chunks(),
        RunConfig(),
        "v1",
        embedder=_fake_embedder,
        client=client,
        include_parents=True,
    )
    assert stats.indexed == 4
    assert stats.skipped == 0


def test_empty_input_no_error():
    client = QdrantClient(":memory:")
    stats = build_index([], RunConfig(), "v1", embedder=_fake_embedder, client=client)
    assert stats.indexed == 0
    assert stats.batches == 0
    assert stats.dim == 0


def test_embedder_failure_wrapped_with_trace_id():
    def bad_embedder(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("boom")

    with pytest.raises(IndexBuildError) as ei:
        build_index(
            _chunks(),
            RunConfig(trace_id="trace-idx-001"),
            "v1",
            embedder=bad_embedder,
            client=QdrantClient(":memory:"),
        )
    assert ei.value.trace_id == "trace-idx-001"
    assert isinstance(ei.value.cause, RuntimeError)


def test_point_ids_deterministic():
    ids = []
    for _ in range(2):
        client = QdrantClient(":memory:")
        build_index(
            _chunks(),
            RunConfig(),
            "v1",
            tenant="tenant_a",
            embedder=_fake_embedder,
            client=client,
        )
        points, _ = client.scroll(collection_name=COLLECTION_NAME, limit=10)
        ids.append({str(p.id) for p in points})
    assert ids[0] == ids[1]
    assert len(ids[0]) == 3
