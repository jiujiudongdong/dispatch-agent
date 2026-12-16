"""gate 单元测试：方向性比较、阈值覆盖、CLI 退出码。"""

from __future__ import annotations

import json

from agentkit.eval_platform.gate import check_gate, main

_BASE = {
    "recall_at_k": 0.9,
    "context_precision": 0.7,
    "citation_accuracy": 0.85,
    "hallucination_rate": 0.1,
    "refusal_accuracy": 0.95,
    "p95_latency_ms": 1000.0,
}


def test_all_metrics_pass():
    assert check_gate(dict(_BASE)).passed


def test_threshold_1_0_fails():
    values = dict(_BASE, recall_at_k=0.9655)
    result = check_gate(values, {"recall_at_k": 1.0})
    assert result.passed is False
    assert any("recall_at_k" in f for f in result.failures)


def test_lower_is_better_direction():
    values = dict(_BASE, hallucination_rate=0.1)
    assert check_gate(values, {"hallucination_rate": 0.05}).passed is False
    assert check_gate(values, {"hallucination_rate": 0.2}).passed is True


def test_missing_metric_fails():
    result = check_gate({"recall_at_k": 1.0})
    assert result.passed is False
    assert any("缺少指标" in f for f in result.failures)


def test_cli_exit_codes(tmp_path, capsys):
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(json.dumps(_BASE), encoding="utf-8")

    assert main(["--metrics", str(metrics_path)]) == 0
    out = capsys.readouterr().out
    assert "GATE PASS" in out

    assert main(["--metrics", str(metrics_path), "--threshold", "recall_at_k=1.0"]) == 1
    out = capsys.readouterr().out
    assert "GATE FAIL" in out
