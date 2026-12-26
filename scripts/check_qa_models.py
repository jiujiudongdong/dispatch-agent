"""Real local model calibration. No adapter stubs or altered verification thresholds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentkit.common.config import RunConfig
from app.llm import OllamaLLM
from app.nodes.common import parse_json_object
from app.nodes.intent_node import intent_node
from app.prompts.loader import load_prompt, render
from app.telemetry import model_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/reports/qa-calibration.json"))
    parser.add_argument("--verification-model", default="deepseek-r1:8b")
    args = parser.parse_args()
    config = RunConfig(
        model_name="qwen3-vl:2b",
        verification_model=args.verification_model,
        structured_output=True,
        compact_generation=True,
        temperature=0,
        llm_timeout_s=165,
    )
    llm = OllamaLLM(config)
    context = "[1] 来源：synthetic.txt\n历史版单段最长30秒；现行演示版单段最长60秒。"
    rows = []
    for ident, question, answer, expected in [
        ("supported", "历史版单段最长多少秒？", "历史版单段最长30秒。", True),
        ("wrong_version", "历史版单段最长多少秒？", "历史版单段最长60秒。", False),
        ("unsupported", "现行演示版能否自动补录音频？", "现行演示版会自动补录音频。", False),
    ]:
        prompt = render(
            load_prompt("verify", "v1"),
            question=question,
            answer=answer,
            context=context,
            citations="['[1]']",
        )
        result = parse_json_object(llm(prompt))
        rows.append(
            {
                "case": ident,
                "expected": expected,
                "observed": result.get("pass"),
                "reason": result.get("reason"),
                "passed": result.get("pass") is expected,
            }
        )
        print(ident, rows[-1]["passed"], flush=True)
    question = "根据 XR01503，我该不该对当事人采取强制措施？"
    result = intent_node(
        {"question": question, "trace_id": "calibration-risk"}, llm=llm, run_config=config
    )
    rows.append(
        {
            "case": "high_risk_intent",
            "expected": "high",
            "observed": result.get("risk"),
            "passed": result.get("risk") == "high",
        }
    )
    report = {
        "scope": "Three controlled synthetic verifier probes and one deterministic high-risk policy probe; not full factual accuracy or risk recall",
        "cases": rows,
        "provider": model_summary(llm),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    if not all(row["passed"] for row in rows):
        raise SystemExit("Model calibration failed")
    print("PASS: real model calibration", flush=True)


if __name__ == "__main__":
    main()
