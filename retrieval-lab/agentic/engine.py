"""Offline agentic retrieval. No access to evaluation labels."""

import re
import time
import uuid
import math
from collections import Counter, defaultdict
from contextlib import contextmanager
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from corpus import MODEL, corpus, encoder, digest


def split_query(q):
    """Split independent requests; retain condition clauses and quoted strings."""
    q = q.strip()
    slots = []
    q = q.replace("§", " ")

    def save(m):
        slots.append(m[0])
        return f"§{len(slots) - 1}§"

    masked = re.sub(r'“[^”]*”|"[^"]*"|《[^》]*》', save, q)
    masked = re.sub(
        r"(?:^|[，,。；;：:\s])(?:其[一二三四五]|第[一二三四五1-5](?:个问题|点)?|[1-5一二三四五])[、.．，,：:）)]\s*",
        "；",
        masked,
    )
    ask = r"怎么|如何|哪里|多久|多少|何时|为啥|为什么|哪[个里张些一]|什么|是否|能否|能不能|会不会|吗|怎么办|哪个|谁|为何|可否|几[次天秒]|咋|多长"
    masked = re.sub(
        r"^(?:我想知道|请问|想了解|请分别说明|帮我查一下)[：:，, ]*", "", masked
    )
    masked = re.sub(r"(?:另外|还有)?(?:再)?问一下[：:，, ]*", "；", masked)
    chunks = re.split(
        r"[？?；;。\n]+|(?:另外|此外|同时还想问|还想问|以及|并且|还有一个问题|还想知道|另一个问题是|顺便问(?:一下)?)[，,：:]?",
        masked,
    )
    parts = []
    for c in chunks:
        c = c.strip(" ，,：:")
        if not c or re.search(
            r"(?:请分别说明|以下问题|几个问题|两个问题|分别回答)$", c
        ):
            continue
        buf = ""
        for x in re.split("[，,]", c):
            if (
                buf
                and re.search(ask, buf)
                and re.search(ask, x)
                and not re.match("如果|当|假如", buf)
            ):
                parts.append(buf)
                buf = ""
            buf += ("，" if buf else "") + x
        if buf:
            parts.append(buf)
    parts = [re.sub(r"§(\d+)§", lambda m: slots[int(m[1])], p) for p in parts]
    parts = list(dict.fromkeys(p for p in parts if len(p) >= 3))
    if len(parts) > 5:
        parts = parts[:4] + ["；".join(parts[4:])]
    if len(parts) < 2:
        return [q]
    if len(re.findall(r"XR\d+", q.upper())) == 1 and all(
        len(x) < 10 for x in parts[1:]
    ):
        return [q]
    for i in range(1, len(parts)):
        if re.match(r"会不会|那它|那这个|结束后|之后|然后|还要|还能|该怎么", parts[i]):
            parts[i] = parts[i - 1][-40:] + "，" + parts[i]
    return parts


def grams(s):
    return [
        m[0] or m[1]
        for m in re.finditer(r"[a-z0-9]+|(?=([\u4e00-\u9fff]{2}))", s.lower())
    ]


class Trace:
    def __init__(self):
        self.events = []

    @contextmanager
    def node(self, name, **data):
        start = time.perf_counter()
        try:
            yield data
        except Exception as exc:
            data["error"] = type(exc).__name__
            raise
        finally:
            self.events.append(
                dict(
                    node=name, ms=round((time.perf_counter() - start) * 1000, 2), **data
                )
            )


class Engine:
    def __init__(self):
        self.rows = corpus()
        self.vec = np.load(MODEL / "docs.npy", allow_pickle=False)
        self.emb = encoder()
        if (
            digest(MODEL / "rerank.onnx")
            != "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b"
        ):
            raise ValueError("reranker checksum")
        if (
            digest(MODEL / "tokenizer.json")
            != "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626"
        ):
            raise ValueError("tokenizer checksum")
        self.tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.tok.enable_truncation(max_length=256)
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 5
        self.model = ort.InferenceSession(
            str(MODEL / "rerank.onnx"), opt, providers=["CPUExecutionProvider"]
        )
        self.ids = {r["code"]: i for i, r in enumerate(self.rows)}
        self.post = defaultdict(list)
        counts = [Counter(grams(r["text"])) for r in self.rows]
        avg = np.mean([sum(c.values()) for c in counts])
        for i, c in enumerate(counts):
            for term, n in c.items():
                self.post[term].append(
                    (i, n * 2.2 / (n + 1.2 * (0.25 + 0.75 * sum(c.values()) / avg)))
                )

    def recall(self, q, t, round_no):
        with t.node("dense", query=q, round=round_no) as log:
            sims = self.vec @ self.emb.encode(
                q, normalize_embeddings=True, show_progress_bar=False
            )
            dense = np.argsort(-sims)[:30].tolist()
            log.update(
                peak=round(float(sims[dense[0]]), 4), first=self.rows[dense[0]]["code"]
            )
        with t.node("bm25_fusion", round=round_no) as log:
            bm = Counter()
            for term in sorted(set(grams(q))):
                posts = self.post.get(term, [])
                for i, tf in posts:
                    bm[i] += tf * math.log((len(sims) + 1) / (len(posts) + 0.5))
            scores = Counter()
            for weight, ranking in [
                (1.5, dense),
                (1, [i for i, _ in bm.most_common(30)]),
            ]:
                for pos, i in enumerate(ranking):
                    scores[i] += weight / (12 + pos)
            ids = [
                self.ids[c] for c in re.findall(r"XR\d+", q.upper()) if c in self.ids
            ]
            pool = list(dict.fromkeys(ids + [i for i, _ in scores.most_common()]))
            log.update(candidates=len(pool), first=self.rows[pool[0]]["code"])
        return pool, sims

    def rank(self, q, pool, sims, t, round_no):
        with t.node("cross_encoder", round=round_no, pairs=len(pool)) as log:
            batch = self.tok.encode_batch([(q, self.rows[i]["text"]) for i in pool])
            raw = self.model.run(
                None,
                {
                    "input_ids": np.array([x.ids for x in batch], dtype=np.int64),
                    "attention_mask": np.array(
                        [x.attention_mask for x in batch], dtype=np.int64
                    ),
                },
            )[0].flatten()
            scores = {}
            for i, v in zip(pool, raw, strict=True):
                code = self.rows[i]["code"]
                exact = code in re.findall(r"XR\d+", q.upper())
                scores[i] = (
                    float(v) + 12 * float(sims[i]) + 20 * exact,
                    float(v),
                    float(sims[i]),
                )
            log.update(
                top=[
                    dict(code=self.rows[i]["code"], logit=round(scores[i][1], 3))
                    for i in sorted(scores, key=scores.get, reverse=True)[:5]
                ]
            )
            return scores

    def search(self, q):
        t = Trace()
        with t.node("decompose") as log:
            parts = split_query(q)
            log.update(parts=parts)
        groups = []
        before = []
        original = None
        if len(parts) > 1:
            with t.node("whole_query") as log:
                whole = self.vec @ self.emb.encode(
                    q, normalize_embeddings=True, show_progress_bar=False
                )
                original = np.argsort(-whole)[:5].tolist()
                log.update(codes=[self.rows[i]["code"] for i in original])
        for part in parts:
            pool, sims = self.recall(part, t, 1)
            if original is None:
                original = np.argsort(-sims)[:5].tolist()
            candidates = list(dict.fromkeys(pool[:12] + np.argsort(-sims)[:5].tolist()))
            before.append(pool[:5])
            ranked = self.rank(part, candidates, sims, t, 1)
            for turn in [1, 2]:
                with t.node("sufficiency", round=turn, query=part) as log:
                    order = sorted(ranked, key=ranked.get, reverse=True)
                    best = order[0]
                    score, cross, sim = ranked[best]
                    explicit = set(re.findall(r"XR\d+", part.upper()))
                    evidence = " ".join(self.rows[i]["text"] for i in order[:3])
                    concepts = re.findall(
                        r"[\u4e00-\u9fff]{2,}(?:费|税率|合同|年限|报价|津贴|金额|价格|单价|许可证|保修期|厂商|审批单位)",
                        part,
                    )
                    unsupported = any(
                        not any(g in evidence for g in grams(x)[-2:]) for x in concepts
                    )
                    requirements = re.findall(
                        r"合同|保修|采购|费用|收费|价格|补贴|法定|税率|报价|津贴|商业许可证|资质|审批单位|正式制度|[多少几]+元",
                        part,
                    )
                    unsupported = unsupported or any(
                        term not in evidence for term in requirements
                    )
                    ok = not unsupported and sim >= 0.47 and cross >= -3.5
                    if explicit:
                        ok = explicit.issubset(
                            {self.rows[i]["code"] for i in order[:5]}
                        )
                    log.update(
                        sufficient=ok,
                        uncertain=bool(ok and not explicit and cross < -2.0),
                        cosine=round(sim, 4),
                        logit=round(cross, 3),
                        missing_concept=unsupported,
                        first=self.rows[best]["code"],
                    )
                if (ok and (explicit or cross >= -2.0)) or turn == 2:
                    break
                with t.node("supplement") as log:
                    alt = re.sub(
                        r"请问|为什么|怎么|如何|一下|怎么办|为啥|是不是|[，。？！?]",
                        "",
                        part,
                    )
                    for a, b in [
                        ("没声音", "无声"),
                        ("找不到", "丢失"),
                        ("老版本", "历史版"),
                        ("传走", "上传"),
                        ("拍照", "静帧拍摄"),
                    ]:
                        alt = alt.replace(a, b)
                    extra, _ = self.recall(alt or part, t, 2)
                    fresh = [i for i in dict.fromkeys(extra + pool) if i not in ranked][
                        :12
                    ]
                    log.update(query=alt, added=len(fresh))
                    if fresh:
                        ranked.update(self.rank(part, fresh, sims, t, 2))
            groups.append((order, ok, ranked))
        with t.node("merge") as log:
            chosen = list(
                dict.fromkeys(
                    i
                    for lane in zip(*(g[0] for g in groups), strict=False)
                    for i in lane
                )
            )[:5]
            hits = [
                {
                    **self.rows[i],
                    "score": round(max(g[2][i][0] for g in groups if i in g[2]), 4),
                }
                for i in chosen
            ]
            status = "sufficient" if all(g[1] for g in groups) else "insufficient"
            log.update(codes=[h["code"] for h in hits], status=status)
        return dict(
            baseline_codes=[self.rows[i]["code"] for i in original],
            fusion_codes=list(
                dict.fromkeys(
                    self.rows[i]["code"]
                    for lane in zip(*before, strict=False)
                    for i in lane
                )
            )[:5],
            trace_id=uuid.uuid4().hex,
            question=q,
            parts=parts,
            status=status,
            hits=hits,
            trace=t.events,
        )
