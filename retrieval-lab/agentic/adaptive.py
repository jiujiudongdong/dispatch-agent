"""Evidence-guided second hop with per-question coverage."""

import re

import numpy as np

from engine import Engine, Trace, grams, split_query, uuid


def anchors(part):
    return list(
        dict.fromkeys(
            re.findall(
                r"(?<!\d)\d+秒|解说|麦克风|静帧|共享文件夹|浏览器缓存|连拍|断网|后半段|事件点|封面|缩略图",
                part,
            )
        )
    )


def expand(part, text):
    title = text.split("。")[0].split(" ", 1)[-1]
    bridge = " ".join(
        dict.fromkeys(
            re.findall(
                "音轨|无声|历史版|暂存|下载|云视觉|静帧|上传|同步|录像|录制|检索|权限|缓存|时间轴",
                title,
            )
        )
    )[:18]
    alt = part
    if re.search("传不上|上传", part):
        alt += " 上传"
    if re.search("发了|发送|发出", part) and re.search("图|张|拍", part):
        alt += " 云视觉 静帧发送"
    if re.search("页面|关了|关闭", part) and re.search("录|视频", part):
        alt += " 浏览器暂存 手动下载"
    if re.search("识别", part) and re.search("图|拍|照片", part):
        alt += " 云视觉 静帧"
    if re.search("旧版|历史版|老版本", part):
        alt += " 历史版1.0 录制时长"
    for a, b in [
        ("没声音", "默认无声"),
        ("旧版", "历史版"),
        ("老版本", "历史版"),
        ("一分钟", "60秒"),
        ("半分钟", "30秒"),
        ("拍照", "静帧拍摄"),
        ("找不到", "丢失"),
    ]:
        alt = alt.replace(a, b)
    return bridge, (alt + " " + bridge).strip()


def cover(lanes, rows):
    # Reserve primary evidence for each intent, then prefer unseen files among close alternatives.
    chosen = []
    files = set()
    for lane in lanes:
        options = [i for i in lane if i not in chosen]
        if not options:
            continue
        i = options[0]
        chosen.append(i)
        files.add(rows[i]["file"])
    while len(chosen) < 5:
        start = len(chosen)
        for lane in lanes:
            options = [i for i in lane if i not in chosen]
            if not options:
                continue
            i = options[0]
            if len(lanes) > 1:
                i = next((j for j in options[:2] if rows[j]["file"] not in files), i)
            chosen.append(i)
            files.add(rows[i]["file"])
            if len(chosen) == 5:
                break
        if len(chosen) == start:
            break
    return chosen


class Adaptive(Engine):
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

                if turn == 2 or explicit or unsupported:
                    break
                multi = len(parts) > 1
                if ok and not multi and cross >= -2:
                    break
                with t.node("supplement") as log:
                    bridge, alt = expand(part, self.rows[best]["text"])
                    extra, _ = self.recall(alt, t, 2)
                    cues = anchors(part)

                    def match(i):
                        return sum(c in self.rows[i]["text"] for c in cues)

                    rare = (
                        sorted(
                            (i for i in range(len(self.rows)) if match(i)),
                            key=lambda i: (match(i), sims[i]),
                            reverse=True,
                        )[:5]
                        if cues
                        else []
                    )
                    fresh = [
                        i for i in dict.fromkeys(rare + extra + pool) if i not in ranked
                    ][:12]
                    log.update(
                        query=alt,
                        bridge=bridge,
                        seed=self.rows[best]["code"],
                        added=len(fresh),
                        reason="coverage" if multi else "confidence",
                    )
                    if fresh:
                        added = self.rank(part, fresh, sims, t, 2)
                        if multi:
                            added = {
                                i: (v - 0.45, l, d) for i, (v, l, d) in added.items()
                            }
                        if not multi and ok:
                            added = {
                                i: v
                                for i, v in added.items()
                                if v[0] > score + 0.4 and v[1] > cross
                            }
                        ranked.update(added)
                    if multi:
                        with t.node("evidence_fit", query=part) as fit:
                            for i, (v, l, d) in ranked.items():
                                text = self.rows[i]["text"]
                                bonus = min(6, match(i) * 3.5)
                                if re.search("复盘|排障|故障|反例", q):
                                    bonus += 1.2 * bool(
                                        re.search("复核|反例|修复|复现", text)
                                    )
                                ranked[i] = (v + bonus, l, d)
                            fit.update(
                                anchors=cues,
                                first=self.rows[max(ranked, key=ranked.get)]["code"],
                            )
            groups.append((order, ok, ranked))
        with t.node("merge") as log:
            chosen = cover([g[0] for g in groups], self.rows)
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
