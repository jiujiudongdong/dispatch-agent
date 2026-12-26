"""Evaluate the local /chat search route against the synthetic 20-file snapshot."""

from __future__ import annotations

import json
import math
import re
import statistics
import time
from pathlib import Path

import httpx

LAB = Path(__file__).resolve().parents[1] / "retrieval-lab" / "agentic"


def coverage(groups, hits):
    """One chunk can match at most one label group even if it contains two identifiers."""
    owners = {}

    def assign(group, seen):
        for i, hit in enumerate(hits[:5]):
            if i in seen or not set(groups[group]).intersection(hit):
                continue
            seen.add(i)
            if i not in owners or assign(owners[i], seen):
                owners[i] = group
                return True
        return False

    return sum(assign(j, set()) for j in range(len(groups)))


def summarize(rows):
    pos = [r for r in rows if r["expected"]]
    neg = [r for r in rows if not r["expected"]]
    return {
        "count": len(rows),
        "positive": len(pos),
        "negative": len(neg),
        "strict_recall_at_5": round(statistics.mean(r["strict"] / r["expected"] for r in pos), 4)
        if pos
        else None,
        "equivalent_recall_at_5": round(
            statistics.mean(r["equivalent"] / r["expected"] for r in pos), 4
        )
        if pos
        else None,
        "strict_complete": sum(r["strict"] == r["expected"] for r in pos),
        "rejected_negative": sum(not r["count"] for r in neg),
        "rejected_positive": sum(not r["count"] for r in pos),
        "p95_ms": sorted(r["ms"] for r in rows)[math.ceil(len(rows) * 0.95) - 1],
    }


def run(client, question):
    start = time.perf_counter()
    response = client.post("/chat", json={"question": question, "mode": "search"})
    response.raise_for_status()
    done = json.loads(response.text.strip().split("data: ")[-1])
    if done.get("route") not in {"search", "no_match"} or not done.get("retrieval_steps"):
        raise RuntimeError("Expected a local BGE snapshot on port 8012")
    return done, round(1000 * (time.perf_counter() - start))


def main():
    out = Path("data/reports")
    out.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url="http://127.0.0.1:8012", trust_env=False, timeout=180) as client:
        first, _ = run(client, "XR01503")
        if not first["evidence"]:
            raise RuntimeError("Load the synthetic collection before running this check")
        version = first["evidence"][0]["version"]
        for split in ["dev", "final"]:
            rows = []
            cases = json.loads((LAB / f"{split}-cases.json").read_text(encoding="utf8"))["cases"]
            for case in cases:
                result, ms = run(client, case["question"])
                if any(e["version"] != version for e in result["evidence"]):
                    raise RuntimeError("Snapshot changed during evaluation")
                identifiers = [re.findall(r"\bXR\d{5}\b", e["text"]) for e in result["evidence"]]
                groups = case["source_groups"]
                rows.append(
                    {
                        "case": case["case_id"],
                        "category": case["category"],
                        "ms": ms,
                        "expected": len(groups),
                        "count": len(identifiers),
                        "strict": coverage([[s["code"]] for s in case["gold"]], identifiers),
                        "equivalent": coverage(groups, identifiers),
                    }
                )
                if len(rows) % 25 == 0:
                    print(split, len(rows), flush=True)
            report = {
                "snapshot": version,
                "overall": summarize(rows),
                "categories": {
                    c: summarize([r for r in rows if r["category"] == c])
                    for c in sorted({r["category"] for r in rows})
                },
                "cases": rows,
            }
            (out / f"search-{split}.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
            )
            print(report["overall"], flush=True)


if __name__ == "__main__":
    main()
