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
from agentkit.data_platform.context_rank import context_scores, use_recording_terms
from agentkit.data_platform.query_plan import (
    alternate_action_query,
    detail_score,
    grams,
    operation_query,
    operation_score,
    split_query,
    symptom_terms,
)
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


def context_bonus(question, text):
    """Prefer evidence for the stated symptom, including direction and counterexamples."""
    # The order of the two signals matters. "A precedes B" is inconsistent
    # with "B precedes A", even when both contain the word "early".
    sound = r"(?:声音|音频|音轨|音声|旁白)"
    visual = r"(?:画面|视频|动作|拍手|口型|字幕|图像)"

    def direction(value):
        for left, right, sign in ((sound, visual, 1), (visual, sound, -1)):
            for word, delta in ((r"早|提前|超前", 1), (r"晚|滞后|落后", -1)):
                if re.search(left + r"[^，。；！？]{0,6}比" + right + r".{0,3}" + word, value):
                    return sign * delta
        return 0

    expected = direction(question)
    if expected:
        if direction(text) == -expected:
            return -6.0
        if re.search(
            sound
            + r"(?:明显|有些|稍有|逐渐)?"
            + (r"(?:滞后|落后)" if expected > 0 else r"(?:提前|超前)"),
            text,
        ):
            return -4.0
    bonus = 0.0
    for earlier, later in (
        (r"提前|早了|早一|过早|偏早", r"滞后|偏晚|延后|晚了|晚一"),
        (r"前半|开头|前面", r"后半|末尾|结尾"),
    ):
        for same, opposite in ((earlier, later), (later, earlier)):
            if re.search(same, question) and not re.search(opposite, question):
                if re.search(opposite, text) and not re.search(same, text):
                    bonus -= 2.5
    for cue in ("拍手", "合并", "暂停", "断网", "缓存", "共享", "麦克风", "标记", "缩略图"):
        if cue in question and cue in text:
            bonus += 1.5
    if re.search(r"怎么|为啥|为什么|是不是|坏了|没录|故障", question):
        # Distinguish observed behavior from the user's assumed diagnosis.
        if re.search(r"并非|并不代表|不等于|不能.{0,10}(?:判断|认定|当作)|实际触发条件", text):
            bonus += 2.0
        if re.search(r"例外|若仍|如果仍|另行|需单独", text):
            bonus += 1.0
    # For an unspecified version, do not silently diagnose it as a legacy-only case.
    if re.search(r"\d+秒", question) and not re.search(
        r"旧|历史|老版|以前|现行|版本|哪版", question
    ):
        if re.search(r"现行|当前版|新版", text) and re.search(r"历史|旧版|老版", text):
            bonus += 1.0
        if re.search(
            r"^(?:.{0,10})(?:历史版|旧版|老版)", text.split("。", 1)[-1]
        ) and not re.search(r"误判|是不是", question):
            bonus -= 1.5
    return max(-3.0, min(4.5, bonus))


def action_bonus(question, text):
    """Prefer the specific operation over a generic symptom after relevance checks."""
    actions = (
        (r"上传|传不上|传上去|传不了", "上传"),
        (r"下载|下不来", "下载"),
        (r"导出|导不出", "导出"),
        (r"导入|导不进", "导入"),
        (r"删除|删不掉", "删除"),
        (r"识别|认不出", "识别"),
        (r"同步|同步不了", "同步"),
    )
    return (
        3.0
        if any(term in text and re.search(pattern, question) for pattern, term in actions)
        else 0.0
    )


def diagnostic_bonus(question, text):
    """A bounded tie-breaker for troubleshooting requests, never a relevance gate."""
    if not re.search(r"为什么|为何|为啥|怎么|是不是|没有|没|不了|不在|不到|丢|故障|坏", question):
        return 0.0
    return 0.5 * sum(
        bool(re.search(pattern, text))
        for pattern in (
            r"误|故障|异常|反例|混淆|缺失|丢失|断点|串线",
            r"触发|复现|却|误以为|误判|失败|导致|以为|实际|其实|表面",
            r"修复|验收|改为|核对|检查|确认",
        )
    )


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
            recording = use_recording_terms(freq, len(rows), config.vocabulary_profile)
            log["vocabulary"] = "recording" if recording else "general"
        # Exact identifiers already constrain the candidate pool. For other compound
        # requests reserve recall budget for each part before scoring shared evidence.
        multi = len(self.parts) > 1
        lanes = []
        lane_scores = []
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
                if required:
                    # Never compare an unrelated embedding when the source ID is explicit.
                    pool = exact
                    log.update(candidates=len(pool), exact=len(exact))
                    if not pool:
                        self.missing.append(index)
                        lanes.append([])
                        lane_scores.append({})
                        continue
                    if len(pool) == 1 and all(term in rows[pool[0]]["text"] for term in conditions):
                        confidence[pool[0]] = 1.0
                        lanes.append(pool)
                        lane_scores.append({pool[0]: 1.0})
                        continue
                operation, cues = (
                    operation_query(part) if recording and multi and not required else ("", ())
                )
                expansion = symptom_terms(part) if recording and multi and not required else []
                expanded = part + " " + " ".join(expansion)
                variants = list(dict.fromkeys(filter(None, (part, expanded.strip(), operation))))
                vectors = embed(variants)
                similarities = {
                    q: matrix @ np.asarray(v, dtype=np.float32)
                    for q, v in zip(variants, vectors, strict=True)
                }
                sim = similarities[part]
                semantic = similarities.get(expanded, sim)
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

                def anchor_rank(i, semantic=semantic, expansion=expansion, rows=rows, sim=sim):
                    return float(sim[i] + semantic[i]) + 0.07 * sum(
                        word in rows[i]["text"] for word in expansion
                    )

                anchored = (
                    sorted(
                        (i for i in range(len(rows)) if duration_hits(i)),
                        key=anchor_rank,
                        reverse=True,
                    )[: 8 if multi else 4]
                    if durations
                    else []
                )
                # Duration observations often express a boundary error without the
                # vocabulary of a manual. Include secondary matches from the title.
                secondary = []
                if multi and not required and durations and expansion:
                    secondary = sorted(
                        (
                            i
                            for i in range(len(rows))
                            if duration_hits(i)
                            and re.search(
                                r"误判|误按|混淆|误解|故障|失效|异常|中断|截断",
                                rows[i]["text"].split("。", 1)[0],
                            )
                        ),
                        key=anchor_rank,
                        reverse=True,
                    )[:6]
                pool = list(dict.fromkeys(exact + anchored + [i for i, _ in fused.most_common()]))
                if required:
                    pool = [i for i in pool if i in exact]
                elif multi:
                    # Give semantic and lexical candidates independent quotas. Fused
                    # ranks alone can drop a strong match exclusive to one retriever.
                    pool = list(
                        dict.fromkeys(
                            anchored
                            + secondary
                            + np.argsort(-sim)[:7].tolist()
                            + [i for i, _ in lexical.most_common(6)]
                            + np.argsort(-semantic)[:8].tolist()
                            + pool
                        )
                    )
                    log.update(expansion_terms=len(expansion))
                context, windows = {}, {}
                if not recording and not required:
                    context, windows = context_scores(part, rows, tokens, freq, pool)
                    by_context = sorted(
                        context,
                        key=lambda i: context[i] + float(sim[i]) * 9 + 12 * fused[i],
                        reverse=True,
                    )
                    pool = list(dict.fromkeys(pool[:5] + by_context[:7] + pool))
                    log["context_candidates"] = len(windows)
                    # A short, lexically strong passage can carry the entire answer
                    # even when its longer surrounding paragraph is off topic.
                    extras = [
                        i
                        for i, _ in lexical.most_common(6)
                        if i in windows and sim[i] < config.threshold and context.get(i, 0) >= 1
                    ]
                    pool = list(dict.fromkeys(pool[:6] + extras + pool))
                    local = [i for i in pool[:12] if i in windows]
                    if local:
                        local_vectors = embed([windows[i] for i in local])
                        for i, v in zip(local, local_vectors, strict=True):
                            sim[i] = max(sim[i], np.dot(v, vectors[0]))
                    log["window_embeddings"] = len(local)
                log.update(candidates=len(pool), exact=len(exact))
            scores = {}
            logit_history = []
            for turn in (1, 2):
                batch = pool[(turn - 1) * 12 : turn * 12]
                if not batch:
                    break
                with self.node("rerank" if turn == 1 else "supplement", part=index) as log:
                    # Don't run the CPU cross-encoder on pairs which cannot pass
                    # the original gate. Keep the same two windows and ID exception.
                    eligible = [
                        i
                        for i in batch
                        if (i in exact or (not required and sim[i] >= config.threshold))
                        and all(term in rows[i]["text"] for term in conditions)
                    ]
                    log.update(skipped=len(batch) - len(eligible))
                    if not eligible:
                        log.update(pairs=0, accepted=len(scores))
                        continue
                    batch = eligible
                    logits = rerank(part, [windows.get(i, rows[i]["text"]) for i in batch])
                    logit_history.extend(logits)
                    for i, value in zip(batch, logits, strict=True):
                        if i in exact or value >= MIN_RERANK_LOGIT:
                            confidence[i] = max(confidence.get(i, 0), float(sim[i]))
                            scores[i] = (
                                value
                                + (
                                    diagnostic_bonus(part, rows[i]["text"])
                                    if multi and recording
                                    else 0
                                )
                                + 12 * float(sim[i])
                                + 20 * (i in exact)
                                + 2.5 * duration_hits(i)
                            )
                    log.update(pairs=len(batch), accepted=len(scores))
                if context and len(scores) >= 3 and max(logits) >= 1:
                    break
                if multi and operation and scores and not secondary and max(logits) >= 0:
                    break
                if (
                    scores
                    and (required.issubset({num for i in scores for num in rows[i]["nums"]}))
                    and (exact or (not multi and max(logits) >= -2))
                ):
                    break
            for i in scores:
                scores[i] += 5 * float(semantic[i] - sim[i]) + sum(
                    0.65 for word in expansion if word in rows[i]["text"]
                )
            if expansion and (
                secondary or not scores or (not operation and max(logit_history, default=-10) < 0)
            ):
                # Re-rank the paraphrase separately, rather than lowering either gate.
                with self.node("rephrase", part=index) as log:
                    batch = [
                        i
                        for i in dict.fromkeys(secondary + pool[:24])
                        if semantic[i] >= config.threshold
                        and all(term in rows[i]["text"] for term in conditions)
                    ][:12]
                    if batch:
                        for i, value in zip(
                            batch, rerank(expanded, [rows[i]["text"] for i in batch]), strict=True
                        ):
                            if value < MIN_RERANK_LOGIT:
                                continue
                            score = value + 12 * float(semantic[i]) + 2.5 * duration_hits(i)
                            confidence[i] = max(confidence.get(i, 0), float(semantic[i]))
                            scores[i] = max(scores.get(i, float("-inf")), score)
                    log.update(pairs=len(batch), accepted=len(scores))
            if operation:
                with self.node("operation", part=index) as log:
                    op_sim = similarities[operation]
                    weights = {
                        i: operation_score(row["text"], cues)
                        + 0.6 * detail_score(part, row["text"])
                        for i, row in enumerate(rows)
                        if op_sim[i] >= config.threshold
                        and all(t in row["text"] for t in conditions)
                    }
                    shortlist = sorted(
                        weights,
                        key=lambda i: (
                            12 * float(op_sim[i])
                            + 4 * float(sim[i])
                            + weights[i]
                            + 2 * duration_hits(i)
                        ),
                        reverse=True,
                    )[:12]
                    if shortlist:
                        extra = rerank(operation, [rows[i]["text"] for i in shortlist])
                        for i, value in zip(shortlist, extra, strict=True):
                            if value < MIN_RERANK_LOGIT:
                                continue
                            score = value + 12 * float(op_sim[i]) + 2.5 * duration_hits(i)
                            confidence[i] = max(confidence.get(i, 0), float(op_sim[i]))
                            scores[i] = max(scores.get(i, float("-inf")), score)
                    for i in scores:
                        scores[i] += 1.35 * weights.get(i, 0)
                    log.update(pairs=len(shortlist), accepted=len(scores))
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
                    logits = rerank(alternative, [rows[i]["text"] for i in batch]) if batch else []
                    for i, value in zip(batch, logits, strict=True):
                        if value >= MIN_RERANK_LOGIT:
                            confidence[i] = max(confidence.get(i, 0), float(alt_sim[i]))
                            scores[i] = value + 12 * float(alt_sim[i]) + 2.5 * duration_hits(i)
                    log.update(pairs=len(batch), accepted=len(scores))
            if not recording and not required:
                for i in scores:
                    scores[i] += context.get(i, 0)
            if recording and multi and not required:
                for i in scores:
                    scores[i] += (
                        detail_score(part, rows[i]["text"])
                        + action_bonus(part, rows[i]["text"])
                        + context_bonus(part, rows[i]["text"])
                    )
            lane = sorted(scores, key=scores.get, reverse=True)
            if not lane:
                self.missing.append(index)
            lanes.append(lane)
            lane_scores.append(scores)
        with self.node("coverage") as log:
            selected = {}
            for rank in range(max(map(len, lanes), default=0)):
                candidates = [
                    (lane[rank], scores[lane[0]] - scores[lane[rank]] + 0.25 * scores[lane[0]])
                    for lane, scores in zip(lanes, lane_scores, strict=True)
                    if rank < len(lane)
                ]
                budget = max(1, min(5, config.top_k))
                if rank and len(candidates) > budget - len(selected):
                    # Break the final slot tie by both distance to the top hit
                    # and uncertainty, not by the order of questions.
                    candidates.sort(key=lambda pair: pair[1])
                for candidate, _ in candidates:
                    if len(selected) < budget:
                        selected.setdefault(candidate, [])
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
                    metadata={
                        **rows[i],
                        "parts": parts,
                        "primary_parts": [n for n in parts if lanes[n - 1][0] == i],
                    },
                )
                for i, parts in selected.items()
            ]
