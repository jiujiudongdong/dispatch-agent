"""Exercise the real model pipeline and strict evaluation through the live API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/reports/evidence-live.json"))
    args = parser.parse_args()
    cases = [
        {
            "case_id": "real-cross",
            "category": "cross",
            "question": "根据 XR01503，回放无声应先检查什么？另外，XR05504 记录的历史版单段最长多少秒？",
            "source_groups": [["XR01503"], ["XR05504"]],
        },
        {
            "case_id": "missing",
            "category": "absent",
            "question": "XR99999 的处理步骤是什么？",
            "should_refuse": True,
        },
    ]
    path = Path("data/eval/evidence-live.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"cases": cases}, ensure_ascii=False, indent=2), encoding="utf8")
    with httpx.Client(base_url="http://127.0.0.1:8012", trust_env=False, timeout=600) as client:
        result = client.post("/eval/run", json={"cases_path": "data/eval/evidence-live.json"})
        result.raise_for_status()
        body = result.json()
    assert body["evidence_metrics"]["complete_at_5"] == 1, body
    assert body["evidence_metrics"]["citation_complete"] == 1, body
    assert body["metrics"]["refusal_accuracy"] == 1, body
    # Preserve the default 5 s gate. CPU generation may legitimately fail latency
    # even when evidence and refusal checks pass.
    assert all(reason.startswith("p95_latency_ms=") for reason in body["failures"]), body
    report = Path(body["report_path"]).with_suffix(".json")
    artifact = json.loads(report.read_text(encoding="utf8"))
    artifact["fixed_cases"] = cases
    artifact["scope"] = "Two known synthetic cases. This checks integration, not model accuracy."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(body, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
