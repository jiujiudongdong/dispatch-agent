"""Run unnumbered cross-file questions against the local QA service, bypassing reuse."""

import argparse
import json
import re
import time
from pathlib import Path

import httpx

from scripts.check_retrieval import LAB, coverage


def attributed_hits(answer, groups, refs):
    """A source in the wrong subanswer earns no credit, even if globally cited."""
    headers = re.findall(r"(?m)^问题 (\d+) ((?:\[\d+\] *)+)$", answer)
    if [key for key, _ in headers] != [str(n + 1) for n in range(len(groups))]:
        return 0
    targets = []
    for (_, labels), group in zip(headers, groups, strict=True):
        numbers = {int(n) for n in re.findall(r"\[(\d+)\]", labels)}
        targets.append(
            [
                str(ref["number"])
                for ref in refs
                if ref["number"] in numbers
                and set(re.findall(r"\bXR\d{5}\b", ref["text"])).intersection(group)
            ]
        )
    return coverage(targets, [[str(ref["number"])] for ref in refs])


def evaluate(client, case):
    started = time.perf_counter()
    events = []
    preview_ms = None
    with client.stream(
        "POST", "/chat", json={"mode": "chat", "question": case["question"], "refresh": True}
    ) as response:
        response.raise_for_status()
        name = ""
        for line in response.iter_lines():
            if line.startswith("event: "):
                name = line[7:]
            elif name and line.startswith("data: "):
                events.append((name, json.loads(line[6:])))
                if name == "evidence" and preview_ms is None:
                    preview_ms = round(1000 * (time.perf_counter() - started))
                name = ""
    done = next(data for event, data in events if event == "done")
    if done.get("cached") or done["route"] not in {"done", "evidence_only", "no_match"}:
        raise RuntimeError(f"Unexpected QA outcome for {case['case_id']}: {done['route']}")
    preview = next((data["evidence"] for event, data in events if event == "evidence"), [])
    refs = done.get("evidence", []) if done["route"] == "done" and done.get("citations") else []

    def codes(items):
        return [re.findall(r"\bXR\d{5}\b", item["text"]) for item in items]

    answer = "".join(data["delta"] for event, data in events if event == "answer")
    return {
        "case": case["case_id"],
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
        "preview_ms": preview_ms,
        "route": done["route"],
        "issue": done.get("issue"),
        "cached": done.get("cached", False),
        "nodes": [data for event, data in events if event == "node"],
        "retrieval_steps": done.get("retrieval_steps", []),
        "input_tokens": done["generation"].get("prompt_tokens"),
        "mode": "extractive"
        if "案例原文摘答" in answer and refs
        else "summary"
        if refs
        else "unverified",
        "output_tokens": done["generation"].get("completion_tokens"),
        "expected": len(case["source_groups"]),
        "candidate_hits": coverage(case["source_groups"], codes(preview)),
        "citation_hits": coverage(case["source_groups"], codes(refs)),
        "cited": codes(refs),
        "answer": answer,
        "attributed_hits": attributed_hits(answer, case["source_groups"], refs),
        "models": [call["stage"] for call in done["generation"]["calls"]],
        "model_ids": sorted({call["model"] for call in done["generation"]["calls"]}),
        "versions": sorted({item["version"] for item in preview}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "final"], default="final")
    parser.add_argument("--limit", type=int, choices=range(1, 16))
    args = parser.parse_args()
    cases = json.loads((LAB / f"{args.split}-cases.json").read_text(encoding="utf8"))["cases"]
    path = Path(
        "data/reports/unanchored.json"
        if args.split == "final"
        else "data/reports/unanchored-dev.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with httpx.Client(base_url="http://127.0.0.1:8012", trust_env=False, timeout=420) as client:
        for case in cases:
            if case["category"] != "跨文件":
                continue
            if args.limit and len(rows) >= args.limit:
                break
            row = evaluate(client, case)
            rows.append(row)
            if len({version for r in rows for version in r["versions"]}) > 1:
                raise RuntimeError("Snapshot changed during evaluation")
            print(row["case"], row["route"], row["citation_hits"], row["elapsed_ms"], flush=True)
            path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
