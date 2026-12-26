"""Opt-in, small-snapshot retrieval using the benchmark models on uploaded files."""

from __future__ import annotations

import hashlib
import math
import os
import re
import threading
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from agentkit.common.result import RetrievalResult
from agentkit.data_platform.chunker import extract_nums
from agentkit.data_platform.query_plan import alternate_action_query, grams, split_query
from agentkit.data_platform.version import active_version
from agentkit.risk_platform import Violation

COLLECTION = "uploaded_bge_zh_v15"
MAX_CHUNKS = 5000
MIN_RERANK_LOGIT = -3.5
INDEX_LOCK = threading.RLock()
MODEL_LOCK = threading.RLock()
DEFAULT_DIR = Path(__file__).resolve().parents[2] / "retrieval-lab" / "agentic" / "models"


@lru_cache(maxsize=1)
def _encoder():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(5, torch.get_num_threads()))
    return SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu", local_files_only=True)


def embed(texts):
    with MODEL_LOCK:
        return _encoder().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


@lru_cache(maxsize=1)
def _reranker():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    directory = Path(os.environ.get("RERANK_DIR", DEFAULT_DIR))
    for name, digest in {
        "rerank.onnx": "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
        "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
    }.items():
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Unexpected reranker artifact")
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 5
    return tokenizer, ort.InferenceSession(
        str(directory / "rerank.onnx"), options, providers=["CPUExecutionProvider"]
    )


def rerank(question, texts):
    import numpy as np

    with MODEL_LOCK:
        tokenizer, model = _reranker()
        batch = tokenizer.encode_batch([(question, t) for t in texts])
        inputs = {
            "input_ids": np.array([x.ids for x in batch], dtype=np.int64),
            "attention_mask": np.array([x.attention_mask for x in batch], dtype=np.int64),
        }
        return model.run(None, inputs)[0].flatten().tolist()


def snapshot(config, tenant):
    """Filter inside Qdrant first. Never build lexical postings from another snapshot."""
    with INDEX_LOCK:
        version = active_version(config)
        if not version:
            return []
        return _snapshot(str(Path(config.qdrant_path).resolve()), tenant, version)


@lru_cache(maxsize=1)
def _snapshot(path, tenant, version):
    # Activated snapshots are immutable. A new version, tenant or path invalidates the cache.
    import numpy as np

    client = QdrantClient(path=path)
    try:
        if not client.collection_exists(COLLECTION):
            return []
        points, more = client.scroll(
            COLLECTION,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key=k, match=MatchValue(value=v))
                    for k, v in (("tenant", tenant), ("index_version", version))
                ]
            ),
            limit=MAX_CHUNKS + 1,
            with_vectors=True,
            with_payload=True,
        )
        if more is not None or len(points) > MAX_CHUNKS:
            raise Violation("SNAPSHOT_LIMIT", "本地检索最多支持 5000 个分块，请缩小文档集", 422)
        if not points:
            return None
        rows = [p.payload for p in points]
        matrix = np.asarray([p.vector for p in points], dtype=np.float32)
        tokens = [Counter(grams(r["text"])) for r in rows]
        freq = Counter(term for doc in tokens for term in doc)
        lengths = [doc.total() for doc in tokens]
        avg = max(1, sum(lengths) / len(rows))
        return rows, matrix, tokens, freq, lengths, avg
    finally:
        client.close()


class LocalSearch:
    """One instance per question. Store only timings and counts in the trace."""

    def __init__(self):
        self.events = []
        self.parts = []
        self.missing = []

    @contextmanager
    def node(self, name, **details):
        start = perf_counter()
        try:
            yield details
        finally:
            self.events.append(
                {"node": name, "elapsed_ms": round((perf_counter() - start) * 1000, 2), **details}
            )

    def __call__(self, query, config, *, tenant="default"):
        import numpy as np

        self.events.clear()
        self.missing.clear()
        self.parts = split_query(query)
        with self.node("snapshot") as log:
            points = snapshot(config, tenant)
            log["chunks"] = len(points[0]) if points else 0
            if not points:
                self.missing = list(range(1, len(self.parts) + 1))
                return []
            rows, matrix, tokens, freq, lengths, avg = points
        lanes = []
        confidence = {}
        for index, part in enumerate(self.parts, 1):
            required = set(extract_nums(part))
            conditions = set(
                re.findall(
                    r"合同|保修|采购|费用|收费|价格|补贴|法定|税率|报价|津贴|商业许可证|资质|审批单位|正式制度|月租费|授权费",
                    part,
                )
            )
            durations = set(re.findall(r"(?<![0-9])[0-9]+秒", part))

            def duration_hits(i, dur=durations):
                if not dur:
                    return 0
                return len(dur.intersection(re.findall(r"(?<![0-9])[0-9]+秒", rows[i]["text"])))

            exact = [i for i, r in enumerate(rows) if required.intersection(r["nums"])]
            with self.node("hybrid", part=index) as log:
                sim = matrix @ np.asarray(embed([part])[0], dtype=np.float32)
                terms = set(grams(part))
                lexical = Counter()
                for i, doc in enumerate(tokens):
                    for term in sorted(terms.intersection(doc)):
                        n = doc[term]
                        lexical[i] += (
                            math.log((len(rows) + 1) / (freq[term] + 0.5))
                            * 2.2
                            * n
                            / (n + 1.2 * (0.25 + 0.75 * lengths[i] / avg))
                        )
                fused = Counter()
                for weight, ranking in [
                    (1.5, np.argsort(-sim)[:30].tolist()),
                    (1, list(dict(lexical.most_common(30)))),
                ]:
                    for pos, i in enumerate(ranking):
                        fused[i] += weight / (12 + pos)
                anchored = (
                    sorted(
                        (i for i in range(len(rows)) if duration_hits(i)),
                        key=lambda i: float(sim[i]),
                        reverse=True,
                    )[:4]
                    if durations
                    else []
                )
                pool = list(dict.fromkeys(exact + anchored + [i for i, _ in fused.most_common()]))
                log.update(candidates=len(pool), exact=len(exact))
            scores = {}
            for turn in (1, 2):
                batch = pool[(turn - 1) * 12 : turn * 12]
                if not batch:
                    break
                with self.node("rerank" if turn == 1 else "supplement", part=index) as log:
                    logits = rerank(part, [rows[i]["text"] for i in batch])
                    for i, value in zip(batch, logits, strict=True):
                        if not all(term in rows[i]["text"] for term in conditions):
                            continue
                        if i in exact or (
                            not required
                            and sim[i] >= config.threshold
                            and value >= MIN_RERANK_LOGIT
                        ):
                            confidence[i] = max(confidence.get(i, 0), float(sim[i]))
                            scores[i] = (
                                value
                                + 12 * float(sim[i])
                                + 20 * (i in exact)
                                + 2.5 * duration_hits(i)
                            )
                    log.update(pairs=len(batch), accepted=len(scores))
                if (
                    scores
                    and (required.issubset({num for i in scores for num in rows[i]["nums"]}))
                    and (exact or max(logits) >= -2)
                ):
                    break
            # Retry only missed short action clauses. Keep both thresholds and the
            # original question; unrelated neighbouring questions must not lend evidence.
            alternative = alternate_action_query(part) if not scores and not required else None
            if alternative:
                with self.node("rephrase", part=index) as log:
                    alt_sim = matrix @ np.asarray(embed([alternative])[0], dtype=np.float32)
                    batch = [
                        i
                        for i in np.argsort(-alt_sim).tolist()
                        if alt_sim[i] >= config.threshold
                        and all(term in rows[i]["text"] for term in conditions)
                    ][:12]
                    if batch:
                        logits = rerank(alternative, [rows[i]["text"] for i in batch])
                        for i, value in zip(batch, logits, strict=True):
                            if value >= MIN_RERANK_LOGIT:
                                confidence[i] = max(confidence.get(i, 0), float(alt_sim[i]))
                                scores[i] = value + 12 * float(alt_sim[i]) + 2.5 * duration_hits(i)
                    log.update(pairs=len(batch), accepted=len(scores))
            lane = sorted(scores, key=scores.get, reverse=True)
            if not lane:
                self.missing.append(index)
            lanes.append(lane)
        with self.node("coverage") as log:
            selected = {}
            for rank in range(max(map(len, lanes), default=0)):
                for lane in lanes:
                    if rank < len(lane) and len(selected) < max(1, min(5, config.top_k)):
                        selected.setdefault(lane[rank], [])
            for n, lane in enumerate(lanes, 1):
                nums = set()
                for i in selected:
                    if i in lane:
                        selected[i].append(n)
                        nums.update(rows[i]["nums"])
                required = set(extract_nums(self.parts[n - 1]))
                if (
                    not required.issubset(nums) or not any(i in selected for i in lane)
                ) and n not in self.missing:
                    self.missing.append(n)
            log.update(parts=len(lanes), missing=len(self.missing), selected=len(selected))
            if self.missing:
                return []
            return [
                RetrievalResult(
                    content=rows[i]["text"],
                    score=round(confidence[i], 4),
                    doc_id=rows[i]["chunk_id"],
                    metadata={**rows[i], "parts": parts},
                )
                for i, parts in selected.items()
            ]
