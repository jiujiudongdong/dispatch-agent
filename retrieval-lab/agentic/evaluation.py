"""Offline grading. Search receives only the question, never case IDs or labels."""

import json
import sys
import time
import re
from statistics import mean
from corpus import ROOT, check, corpus, digest, load
from engine import Engine


def groups_for(c, lookup):
    explicit = c.get("source_groups")
    if explicit is not None:
        groups = [set(g) for g in explicit]
        if len(groups) != len(c["gold"]) or any(
            s["code"] not in g or not g.issubset(lookup)
            for s, g in zip(c["gold"], groups, strict=True)
        ):
            raise ValueError("invalid source groups")
        return groups
    groups = []
    rules = json.loads((ROOT / "equivalents.json").read_text(encoding="utf-8-sig"))
    for src in c["gold"]:
        code = src["code"]
        row = lookup[code]
        if (row["file"], row["block"]) != (src["file"], src["block"]):
            raise ValueError(src)
        group = {code}
        if c["category"] != "编号定位":
            for rule in rules:
                if (
                    len(c["gold"]) == 1
                    and code in rule["anchors"]
                    and re.search(rule["intent"], c["question"])
                ):
                    group.update(rule["also_accept"])
        if not group.issubset(lookup):
            raise ValueError(group - set(lookup))
        groups.append(group)
    return groups


def score(groups, ranked):
    # One returned passage can cover at most one required source.
    owner = {}

    def assign(i, seen):
        for code in ranked[:5]:
            if code in seen or code not in groups[i]:
                continue
            seen.add(code)
            if code not in owner or assign(owner[code], seen):
                owner[code] = i
                return True
        return False

    for i in range(len(groups)):
        assign(i, set())
    first = next(
        (1 / i for i, k in enumerate(ranked[:5], 1) if any(k in g for g in groups)), 0
    )
    return {
        "recall": len(owner) / len(groups),
        "complete": len(owner) == len(groups),
        "mrr": first,
    }


def stats(rows):
    pos = [r for r in rows if r["groups"]]
    neg = [r for r in rows if not r["groups"]]

    def summary(key):
        return {
            k: round(mean(x[key][k] for x in pos), 4)
            for k in ("recall", "complete", "mrr")
        }

    return dict(
        n=len(rows),
        positive=len(pos),
        negative=len(neg),
        equivalent_cases=sum(any(len(g) > 1 for g in r["groups"]) for r in pos),
        **(
            {
                k: summary(k)
                for k in ["baseline", "fusion", "strict", "equivalent", "usable"]
            }
            if pos
            else {}
        ),
        abstained_negatives=sum(r["status"] == "insufficient" for r in neg),
        abstained_positives=sum(r["status"] == "insufficient" for r in pos),
        supplements=sum(
            any(e["node"] == "supplement" for e in r["trace"]) for r in rows
        ),
        p95_ms=sorted(x["elapsed_ms"] for x in rows)[(len(rows) * 95 - 1) // 100],
    )


def freeze():
    return {
        f: digest(ROOT / f)
        for f in [
            "corpus.py",
            "engine.py",
            "evaluation.py",
            "equivalents.json",
            "models/docs.npy",
            "models/rerank.onnx",
            "models/tokenizer.json",
        ]
    }


def evaluate(split):
    if split not in ("dev", "final"):
        raise ValueError(split)
    manifest = freeze()
    if split == "final":
        dev = json.loads((ROOT / "dev-report.json").read_text(encoding="utf8"))
        if manifest != dev["frozen"]:
            raise ValueError("rerun dev before final")
        if (ROOT / "final-report.json").exists():
            raise FileExistsError("Final result already archived")
    name = "开发集.json" if split == "dev" else "留出集.json"
    path = check(name)
    cases = load(name)["cases"]
    if len(cases) != (150 if split == "dev" else 50) or len(
        {c["case_id"] for c in cases}
    ) != len(cases):
        raise ValueError(name)
    if split == "final":
        dev = load("开发集.json")["cases"]
        if {c["question"] for c in cases} & {c["question"] for c in dev}:
            print(
                "WARNING: same question text across splits; retain frozen split and report count"
            )
    lookup = {r["code"]: r for r in corpus()}
    labels = [groups_for(c, lookup) for c in cases]
    materialized = [
        {**c, "source_groups": [sorted(g) for g in groups]}
        for c, groups in zip(cases, labels, strict=True)
    ]
    (ROOT / (split + "-cases.json")).write_text(
        json.dumps({"cases": materialized}, ensure_ascii=False, indent=2),
        encoding="utf8",
    )
    e = Engine()
    rows = []
    with (ROOT / (split + "-traces.jsonl")).open("w", encoding="utf8") as out:
        for c, groups in zip(cases, labels, strict=True):
            start = time.perf_counter()
            r = e.search(c["question"])
            r.update(
                elapsed_ms=round((time.perf_counter() - start) * 1000, 2),
                case_id=c["case_id"],
                category=c["category"],
                groups=[sorted(g) for g in groups],
            )
            if groups:
                strict = [{g["code"]} for g in c["gold"]]
                codes = [h["code"] for h in r["hits"]]
                r.update(
                    baseline=score(strict, r["baseline_codes"]),
                    fusion=score(strict, r["fusion_codes"]),
                    strict=score(strict, codes),
                    equivalent=score(groups, codes),
                    usable=score(groups, codes if r["status"] == "sufficient" else []),
                )
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            rows.append(r)
    report = dict(
        frozen=manifest,
        dataset=digest(path),
        shared_questions=len(
            {x["question"] for x in cases} & {x["question"] for x in dev}
        )
        if split == "final"
        else None,
        overall=stats(rows),
        categories={
            k: stats([r for r in rows if r["category"] == k])
            for k in sorted({x["category"] for x in rows})
        },
    )
    (ROOT / (split + "-report.json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(report["overall"])


if __name__ == "__main__":
    evaluate(sys.argv[1])
