"""Run unnumbered cross-file questions against the local QA service, bypassing reuse."""

import json
import re
import time
from pathlib import Path

import httpx

from scripts.check_retrieval import LAB, coverage


def evaluate(client, case):
    started = time.perf_counter()
    response = client.post(
        "/chat", json={"mode": "chat", "question": case["question"], "refresh": True}
    )
    response.raise_for_status()
    events = [
        (name[7:], json.loads(data[6:]))
        for block in response.text.strip().split("\n\n")
        for name, data in [block.split("\n", 1)]
    ]
    done = next(data for event, data in events if event == "done")
    if done.get("cached") or done["route"] not in {"done", "evidence_only", "no_match"}:
        raise RuntimeError(f"Unexpected QA outcome for {case['case_id']}: {done['route']}")
    preview = next((data["evidence"] for event, data in events if event == "evidence"), [])
    refs = done.get("evidence", []) if done["route"] == "done" and done.get("citations") else []

    def codes(items):
        return [re.findall(r"\bXR\d{5}\b", item["text"]) for item in items]

    return {
        "case": case["case_id"],
        "elapsed_ms": round((time.perf_counter() - started) * 1000),
        "route": done["route"],
        "issue": done.get("issue"),
        "expected": len(case["source_groups"]),
        "candidate_hits": coverage(case["source_groups"], codes(preview)),
        "citation_hits": coverage(case["source_groups"], codes(refs)),
        "cited": codes(refs),
        "answer": "".join(data["delta"] for event, data in events if event == "answer"),
        "models": [call["stage"] for call in done["generation"]["calls"]],
        "versions": sorted({item["version"] for item in preview}),
    }


def main():
    cases = json.loads((LAB / "final-cases.json").read_text(encoding="utf8"))["cases"]
    path = Path("data/reports/unanchored.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with httpx.Client(base_url="http://127.0.0.1:8012", trust_env=False, timeout=420) as client:
        for case in cases:
            if case["category"] != "跨文件":
                continue
            row = evaluate(client, case)
            rows.append(row)
            if len({version for r in rows for version in r["versions"]}) > 1:
                raise RuntimeError("Snapshot changed during evaluation")
            print(row["case"], row["route"], row["citation_hits"], row["elapsed_ms"], flush=True)
            path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
