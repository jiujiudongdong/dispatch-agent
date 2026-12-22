import json
import sys
import time

from adaptive import Adaptive
from corpus import ROOT, check, corpus, digest, load
from evaluation import freeze, groups_for, score, stats


def evaluate(split):
    if split not in ("dev", "final"):
        raise ValueError(split)
    manifest = freeze()
    for name in ("adaptive.py", "bench_v2.py"):
        manifest[name] = digest(ROOT / name)
    if (
        split == "final"
        and manifest
        != json.loads((ROOT / "v2-dev-report.json").read_text(encoding="utf8"))[
            "frozen"
        ]
    ):
        raise ValueError("Run development evaluation with current code first")
    dev = load("开发集.json")["cases"]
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
    (ROOT / ("v2-" + split + "-cases.json")).write_text(
        json.dumps({"cases": materialized}, ensure_ascii=False, indent=2),
        encoding="utf8",
    )
    e = Adaptive()
    rows = []
    with (ROOT / ("v2-" + split + "-traces.jsonl")).open("w", encoding="utf8") as out:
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
    (ROOT / ("v2-" + split + "-report.json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(report["overall"])


if __name__ == "__main__":
    evaluate(sys.argv[1])
