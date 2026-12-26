"""Compare real model profiles against identical questions, without answer caching."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from dataclasses import replace
from pathlib import Path

import httpx

from agentkit.common.config import RunConfig
from agentkit.common.trace import generate_trace_id
from agentkit.data_platform.local_search import LocalSearch
from agentkit.data_platform.version import active_version
from app.graph.agent_state import initial_state
from app.graph.builder import build_graph, graph_config
from app.llm import OllamaLLM
from app.nodes.common import evidence_for
from app.telemetry import model_summary


def facts_present(case, answer):
    """Do not let a fact in one subanswer satisfy a different subquestion."""
    import re

    if not all(any(word in answer for word in group) for group in case["facts"]):
        return False
    if not case.get("fact_sections"):
        return True
    spans = re.split(r"(?m)^问题 (\d+) \[[^\n]+\]\n", answer)
    sections = dict(zip(spans[1::2], spans[2::2], strict=True))
    return all(
        ident in sections
        and all(any(word in sections[ident] for word in group) for group in groups)
        for ident, groups in case["fact_sections"].items()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["baseline", "fast", "both", "cross"], default="both")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("data/reports/qa-latency.json"))
    parser.add_argument("--fast-verifier", default="qwen3:4b-instruct-2507-q4_K_M")
    parser.add_argument("--fast-model", default="qwen3:4b-instruct-2507-q4_K_M")
    parser.add_argument("--batch-generation", action="store_true")
    parser.add_argument("--brief-verification", action="store_true")
    parser.add_argument("--case-id")
    parser.add_argument("--cross-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 5:
        parser.error("repeats must be 1..5")
    fixture = Path(__file__).resolve().parents[1] / "examples/performance_cases.json"
    cases = json.loads(fixture.read_text(encoding="utf8"))["cases"]
    if args.cross_only:
        cases = [case for case in cases if len(case["sources"]) > 1]
    if args.case_id:
        cases = [case for case in cases if case["id"] == args.case_id]
        if not cases:
            parser.error("Unknown case id")
    base = RunConfig(local_retrieval=True, structured_output=True, temperature=0, llm_timeout_s=165)
    version = active_version(base)
    search = LocalSearch()
    if not search("XR01503", base):
        raise RuntimeError("Import the complete 20-file synthetic collection first")
    tags = httpx.get("http://127.0.0.1:11434/api/tags", trust_env=False, timeout=10)
    tags.raise_for_status()
    report = {
        "snapshot": version,
        "model_inventory": [
            {
                "name": model["name"],
                "digest": model.get("digest"),
                "size_bytes": model.get("size"),
                "details": model.get("details"),
            }
            for model in tags.json().get("models", [])
        ],
        "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "prompt_sha256": {
            p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in (Path(__file__).resolve().parents[1] / "app/prompts").glob("*.md")
        },
        "platform": platform.system(),
        "profiles": {},
        "scope": f"{len(cases)} known synthetic questions, repeated {args.repeats} times. No answer cache. Not a general accuracy estimate.",
        "model_loading": "Initial generator and retrieval warm-up excluded; per-request verifier loading and all later model switches included in elapsed_ms and provider.load_ms.",
    }
    specs = [
        (
            "baseline",
            "deepseek-r1:8b",
            False,
            None,
            args.batch_generation,
            args.brief_verification,
            False,
        ),
        (
            "fast",
            args.fast_model,
            True,
            args.fast_verifier,
            args.batch_generation,
            args.brief_verification,
            True,
        ),
    ]
    if args.profile == "cross":
        specs = [
            ("control", "qwen3-vl:2b", True, "deepseek-r1:8b", False, False, True),
            ("optimized", args.fast_model, True, args.fast_verifier, True, True, True),
        ]
    for label, model, retrieval_first, judge, batched, brief, compact in specs:
        if args.profile not in {"both", "cross", label}:
            continue
        config = replace(
            base,
            model_name=model,
            retrieval_first=retrieval_first,
            compact_generation=compact,
            verification_model=judge,
            batch_generation=batched,
            brief_verification=brief,
        )
        start = time.perf_counter()
        r = httpx.post(
            "http://127.0.0.1:11434/api/generate",
            json={"model": model, "prompt": "", "keep_alive": "2m", "options": {"num_ctx": 4096}},
            trust_env=False,
            timeout=180,
        )
        r.raise_for_status()
        loading = round((time.perf_counter() - start) * 1000, 2)
        rows = []
        for iteration in range(args.repeats):
            for case in cases:
                if active_version(config) != version:
                    raise RuntimeError("Snapshot changed during benchmark")
                llm = OllamaLLM(config)
                graph = build_graph(llm, config, retriever=search)
                trace = generate_trace_id()
                start = time.perf_counter()
                result = graph.invoke(
                    initial_state(case["question"], trace_id=trace), graph_config(trace)
                )
                elapsed = round((time.perf_counter() - start) * 1000, 2)
                refs = evidence_for(result.get("docs", []), result.get("citations", []))
                answer = result.get("answer") or ""
                verified = bool(result.get("verify_passed")) and not result.get("degraded")
                source_ok = all(
                    any(code in ref["text"] for ref in refs) for code in case["sources"]
                )
                facts = facts_present(case, answer)
                passed = (
                    (verified and source_ok and facts)
                    if case["sources"]
                    else not result.get("docs")
                )
                rows.append(
                    {
                        "case": case["id"],
                        "question": case["question"],
                        "expectation": {
                            k: v for k, v in case.items() if k not in {"question", "id"}
                        },
                        "repeat": iteration,
                        "elapsed_ms": elapsed,
                        "passed": passed,
                        "verified": verified,
                        "source_ok": source_ok,
                        "fact_checks_ok": facts,
                        "answer": answer,
                        "citations": result.get("citations", []),
                        "nodes": result.get("history", []),
                        "provider": model_summary(llm),
                    }
                )
                print(label, iteration, case["id"], elapsed, passed, flush=True)
                if not passed:
                    print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
        latencies = sorted(r["elapsed_ms"] for r in rows)
        report["profiles"][label] = {
            "model": model,
            "batch_generation": config.batch_generation,
            "brief_verification": config.brief_verification,
            "compact_refs": config.compact_refs,
            "retrieval_first": retrieval_first,
            "compact_generation": compact,
            "verification_model": config.verification_model,
            "warmup_ms": loading,
            "n": len(rows),
            "passed": sum(r["passed"] for r in rows),
            "median_ms": statistics.median(latencies),
            "p95_ms": latencies[math.ceil(0.95 * len(rows)) - 1],
            "meets_5_second_p95": latencies[math.ceil(0.95 * len(rows)) - 1] <= 5000,
            "cases": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    if any(v["passed"] != v["n"] for v in report["profiles"].values()):
        raise SystemExit("Some cases failed quality checks")
    print("Saved " + str(args.output), flush=True)


if __name__ == "__main__":
    main()
