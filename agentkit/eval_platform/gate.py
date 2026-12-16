"""指标门禁：任一指标不达标即失败，供 CI 使用（非 0 退出码）。

方向约定：
- 越高越好的指标（recall_at_k / context_precision / citation_accuracy /
  refusal_accuracy）：值 < 阈值 即失败
- 越低越好的指标（hallucination_rate / p95_latency_ms）：值 > 阈值 即失败

用法：
    python -m agentkit.eval_platform.gate --metrics metrics.json \
        --threshold recall_at_k=1.0
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_THRESHOLDS: dict[str, float] = {
    "recall_at_k": 0.8,
    "context_precision": 0.6,
    "citation_accuracy": 0.8,
    "hallucination_rate": 0.2,
    "refusal_accuracy": 0.9,
    "p95_latency_ms": 5000.0,
}

_HIGHER_IS_BETTER = {
    "recall_at_k",
    "context_precision",
    "citation_accuracy",
    "refusal_accuracy",
}


@dataclass
class GateResult:
    passed: bool
    failures: list[str] = field(default_factory=list)


def check_gate(
    values: dict[str, float],
    thresholds: dict[str, float] | None = None,
) -> GateResult:
    """按方向性比较指标与阈值，返回门禁结果。"""
    merged = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    failures: list[str] = []
    for key, limit in merged.items():
        if key not in values:
            failures.append(f"缺少指标: {key}")
            continue
        value = float(values[key])
        if key in _HIGHER_IS_BETTER:
            if value < limit:
                failures.append(f"{key}={value:.4f} < 阈值 {limit}")
        elif value > limit:
            failures.append(f"{key}={value:.4f} > 阈值 {limit}")
    return GateResult(passed=not failures, failures=failures)


def _parse_overrides(items: list[str]) -> dict[str, float]:
    overrides: dict[str, float] = {}
    for item in items:
        key, _, raw = item.partition("=")
        key = key.strip()
        if not key or not raw.strip():
            raise ValueError(f"阈值格式应为 key=value: {item}")
        overrides[key] = float(raw)
    return overrides


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评测指标门禁")
    parser.add_argument("--metrics", required=True, help="指标 JSON 文件路径")
    parser.add_argument(
        "--threshold",
        action="append",
        default=[],
        help="覆盖阈值，如 recall_at_k=1.0（可多次指定）",
    )
    args = parser.parse_args(argv)

    data = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    values = {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}
    result = check_gate(values, _parse_overrides(args.threshold))

    if result.passed:
        print("GATE PASS")
        return 0
    for failure in result.failures:
        print(f"GATE FAIL: {failure}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
