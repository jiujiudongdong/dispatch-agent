"""索引构建：批量向量化 + 写入 Qdrant（本地模式）。

规则（见 docs/TRAE_TASKS.md 第 3 段）：
- embedding 模型与批量大小全部从 RunConfig 读（embedding_model / embed_batch_size）
- 写入 Qdrant 本地模式（config.qdrant_path 持久化，无需起服务）；
  生产环境把 client 换成 Qdrant 服务端地址即可，接口不变
- payload 固定携带 tenant / index_version / nums / parent_id + 四维标签
- 默认只索引子块与表格块，父块只做上下文（include_parents=True 可包含）
- 测试可注入 Fake embedder 与内存版 QdrantClient，不依赖外部服务
- 异常不吞：先记 trace_id 与原始异常，再抛 IndexBuildError
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from agentkit.common.config import RunConfig
from agentkit.common.errors import IndexBuildError
from agentkit.common.trace import TraceLogger
from agentkit.data_platform.tagger import TaggedChunk

# 写入函数签名：一批文本 -> 一批等长向量
Embedder = Callable[[list[str]], list[list[float]]]

COLLECTION_NAME = "spec_chunks"


class OllamaEmbedder:
    """Ollama 的 OpenAI 兼容 /embeddings 客户端（生产换 vLLM，接口不变）。"""

    def __init__(self, config: RunConfig) -> None:
        self._config = config
        self._client = None

    def __call__(self, texts: list[str]) -> list[list[float]]:
        if self._client is None:
            from openai import OpenAI

            # Ollama 本地服务无需鉴权，"ollama" 仅为 OpenAI SDK 要求的占位值
            self._client = OpenAI(
                base_url=self._config.ollama_base_url,
                api_key="ollama",
                timeout=self._config.llm_timeout_s,
                max_retries=0,
            )
        resp = self._client.embeddings.create(
            model=self._config.embedding_model,
            input=texts,
        )
        return [d.embedding for d in resp.data]


@dataclass
class IndexStats:
    """一次索引构建的统计。"""

    collection: str
    tenant: str
    index_version: str
    indexed: int
    skipped: int
    batches: int
    dim: int


def _point_id(tenant: str, index_version: str, chunk_id: str) -> str:
    """稳定 point id：同租户/同版本/同 chunk 重复写入幂等。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{tenant}:{index_version}:{chunk_id}"))


def _embed_text(tagged: TaggedChunk) -> str:
    clause = tagged.chunk.clause
    return f"{clause}\n{tagged.chunk.text}" if clause else tagged.chunk.text


def _payload(tagged: TaggedChunk, tenant: str, index_version: str) -> dict:
    chunk = tagged.chunk
    tags = tagged.tags
    return {
        "chunk_id": chunk.chunk_id,
        "parent_id": chunk.parent_id,
        "page": chunk.page,
        "block": chunk.block,
        "file": chunk.file,
        "clause": chunk.clause,
        "text": chunk.text,
        "nums": list(chunk.nums),
        "tenant": tenant,
        "index_version": index_version,
        "level": tags.level,
        "industry": tags.industry,
        "time": tags.time,
        "type": tags.type,
    }


def _select_chunks(
    tagged_chunks: list[TaggedChunk], include_parents: bool
) -> tuple[list[TaggedChunk], int]:
    """默认只索引子块与表格块；父块跳过并计数。"""
    selected: list[TaggedChunk] = []
    skipped = 0
    for tagged in tagged_chunks:
        chunk = tagged.chunk
        is_table = ":t" in chunk.chunk_id
        if chunk.parent_id is None and not is_table and not include_parents:
            skipped += 1
            continue
        selected.append(tagged)
    return selected, skipped


def _ensure_collection(client: QdrantClient, name: str, dim: int) -> None:
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )


def build_index(
    tagged_chunks: list[TaggedChunk],
    config: RunConfig,
    index_version: str,
    *,
    tenant: str = "default",
    embedder: Embedder | None = None,
    client: QdrantClient | None = None,
    collection_name: str = COLLECTION_NAME,
    include_parents: bool = False,
) -> IndexStats:
    """批量向量化并写入向量库，返回统计信息。"""
    logger = TraceLogger(trace_id=config.trace_id, node="indexer")
    embed_fn = embedder or OllamaEmbedder(config)
    qdrant = client or QdrantClient(path=config.qdrant_path)

    try:
        selected, skipped = _select_chunks(tagged_chunks, include_parents)
        batch_size = max(1, config.embed_batch_size)
        indexed = 0
        batches = 0
        dim = 0

        for start in range(0, len(selected), batch_size):
            batch = selected[start : start + batch_size]
            vectors = embed_fn([_embed_text(t) for t in batch])
            if len(vectors) != len(batch):
                raise IndexBuildError(
                    f"向量数量与文本数量不一致: {len(vectors)} != {len(batch)}",
                    trace_id=logger.trace_id,
                )
            if dim == 0:
                dim = len(vectors[0])
                if dim == 0:
                    raise IndexBuildError("embedding 维度为 0", trace_id=logger.trace_id)
                _ensure_collection(qdrant, collection_name, dim)

            points = [
                PointStruct(
                    id=_point_id(tenant, index_version, tagged.chunk.chunk_id),
                    vector=vector,
                    payload=_payload(tagged, tenant, index_version),
                )
                for tagged, vector in zip(batch, vectors, strict=True)
            ]
            qdrant.upsert(collection_name=collection_name, points=points)
            indexed += len(points)
            batches += 1
    except IndexBuildError:
        raise
    except Exception as exc:  # noqa: BLE001 - 统一转换为业务异常
        logger.error("index build failed", error=repr(exc))
        raise IndexBuildError("索引构建失败", trace_id=logger.trace_id, cause=exc) from exc

    logger.info(
        "index done",
        indexed=indexed,
        skipped=skipped,
        batches=batches,
        tenant=tenant,
        index_version=index_version,
    )
    return IndexStats(
        collection=collection_name,
        tenant=tenant,
        index_version=index_version,
        indexed=indexed,
        skipped=skipped,
        batches=batches,
        dim=dim,
    )
