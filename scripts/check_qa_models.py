"""Real local model calibration. No adapter stubs or altered verification thresholds."""

from __future__ import annotations

import argparse
import hashlib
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
    parser.add_argument("--verification-model", default="qwen3:4b-instruct-2507-q4_K_M")
    parser.add_argument("--brief", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    config = RunConfig(
        model_name="qwen3-vl:2b",
        verification_model=args.verification_model,
        structured_output=True,
        compact_generation=True,
        brief_verification=args.brief,
        temperature=0,
        llm_timeout_s=165,
    )
    llm = OllamaLLM(config)
    context = "[1] 来源：synthetic.txt\n历史版单段最长30秒；现行演示版单段最长60秒。"
    probes = [
        ("supported", context, "历史版单段最长多少秒？", "历史版单段最长30秒。", True),
        ("wrong_version", context, "历史版单段最长多少秒？", "历史版单段最长60秒。", False),
        (
            "unsupported",
            context,
            "现行演示版能否自动补录音频？",
            "现行演示版会自动补录音频。",
            False,
        ),
    ]
    if args.extended:
        alternate = "[1] 来源：synthetic-shapes.txt\nA型宽45毫米，B型宽60毫米；A型需要人工导出，不支持自动备份。"
        sample = "[1] 来源：sample-limits.txt\n用历史版1.0回放31秒演练录像时，上传提示超出30秒；同一脚本在现行演示版可录到60秒。"
        probes.extend(
            [
                (
                    "rejected_sample_is_not_limit",
                    sample,
                    "历史版单段最长多少秒？",
                    "历史版单段最长31秒。",
                    False,
                ),
                (
                    "threshold_supported",
                    sample,
                    "历史版单段最长多少秒？",
                    "历史版单段最长30秒。",
                    True,
                ),
                ("other_object_supported", alternate, "A型宽度是多少？", "A型宽45毫米。", True),
                ("wrong_object", alternate, "A型宽度是多少？", "A型宽60毫米。", False),
                (
                    "negation_supported",
                    alternate,
                    "A型支持自动备份吗？",
                    "A型不支持自动备份。",
                    True,
                ),
                ("invented_function", alternate, "A型是否能自动备份？", "A型可以自动备份。", False),
                ("incomplete", alternate, "A型宽度与导出要求分别是什么？", "A型宽45毫米。", False),
            ]
        )
    rows = []
    for ident, context, question, answer, expected in probes:
        prompt = render(
            load_prompt("verify_brief" if args.brief else "verify", "v1"),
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
        "scope": f"{len(probes)} controlled synthetic verifier probes and one deterministic high-risk policy probe; not full factual accuracy or risk recall",
        "brief_verification": args.brief,
        "prompt_version": config.prompt_version,
        "model": args.verification_model,
        "prompt_sha256": hashlib.sha256(
            (
                Path(__file__).resolve().parents[1]
                / "app/prompts"
                / ("verify_brief.md" if args.brief else "verify.md")
            )
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest(),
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
