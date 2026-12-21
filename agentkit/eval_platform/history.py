"""保留每次评测的有效门槛、指标和索引版本。"""

import math

from agentkit.common.platform import Ledger
from agentkit.eval_platform.gate import DEFAULT_THRESHOLDS, check_gate
from agentkit.risk_platform import Violation


def thresholds_for(overrides: dict | None) -> dict:
    limits = DEFAULT_THRESHOLDS | (overrides or {})
    for key, value in limits.items():
        if (
            key not in DEFAULT_THRESHOLDS
            or not math.isfinite(value)
            or value < 0
            or (key != "p95_latency_ms" and value > 1)
        ):
            raise Violation("INVALID_THRESHOLD", "请检查评测指标名及阈值", 422)
    return limits


def record_run(
    ledger: Ledger, trace: str, values: dict, limits: dict, runs: list, version: str | None
):
    gate = check_gate(values, limits)
    errors = sum(bool(r.error) for r in runs)
    if errors:
        gate.passed = False
        gate.failures.append(f"执行异常 {errors} 条")
    ledger.record(
        "eval",
        trace,
        "evaluate",
        "passed" if gate.passed else "failed",
        version=version,
        total=len(runs),
        metrics=values,
        thresholds=limits,
        failures=gate.failures,
        errors=errors,
    )
    return gate
