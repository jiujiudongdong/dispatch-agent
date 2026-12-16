"""metrics 单元测试：六项指标口径与 docs/metrics.md 一致。"""

from __future__ import annotations

import pytest

from agentkit.common.errors import MetricsError
from agentkit.common.result import RetrievalResult, RunResult
from agentkit.eval_platform.cases import EvalCase
from agentkit.eval_platform.metrics import compute_metrics
from agentkit.eval_platform.runner import CaseRun


def _doc(num: str, doc_id: str = "d1", file: str = "合成规范.docx") -> RetrievalResult:
    return RetrievalResult(
        content=f"包含 {num} 的合成正文。",
        score=0.9,
        doc_id=doc_id,
        metadata={"file": file, "nums": [num]},
    )


def _run(
    case_id: str,
    answer: str | None,
    docs: list[RetrievalResult] | None = None,
    *,
    error: str | None = None,
    elapsed: int = 10,
) -> CaseRun:
    result = None if error else RunResult(answer=answer, docs=docs or [])
    return CaseRun(
        case_id=case_id,
        result=result,
        error=error,
        elapsed_ms=elapsed,
        trace_id=f"trace-{case_id}",
    )


def _dataset():
    cases = [
        EvalCase("c1", "基础", "q1", expected_sources=["GB/T 19001-2016"]),
        EvalCase("c2", "基础", "q2", expected_sources=["GB/T 99999-2020"]),
        EvalCase("c3", "拒答", "q3", should_refuse=True),
        EvalCase("c4", "拒答", "q4", should_refuse=True),
        EvalCase("c5", "幻觉", "q5", expected_sources=["GB/T 19001-2016"]),
        EvalCase("c6", "异常", "q6", expected_sources=["GB/T 19001-2016"]),
        EvalCase("c7", "边界", "q7", expected_sources=["GB/T 19001-2016"]),
    ]
    runs = [
        _run("c1", "依据 GB/T 19001-2016，应满足要求。", [_doc("GB/T 19001-2016")], elapsed=10),
        _run("c2", "答案文本。", [_doc("GB/T 19001-2016")], elapsed=20),
        _run("c3", None, elapsed=30),
        _run("c4", "不应作答却作答。", [_doc("GB/T 19001-2016")], elapsed=40),
        _run("c5", "依据 GB/T 88888-2021 执行。", [_doc("GB/T 19001-2016")], elapsed=50),
        _run("c6", None, error="RuntimeError: boom", elapsed=999),
        _run("c7", None, [_doc("GB/T 19001-2016")], elapsed=60),
    ]
    return cases, runs


def test_six_metrics_values():
    cases, runs = _dataset()
    m = compute_metrics(runs, cases)

    # 非拒答 5 条：c1 命中、c2 未命中、c5 命中、c6 执行失败记未命中、c7 命中
    assert m.recall_at_k == pytest.approx(3 / 5)
    assert m.context_precision == pytest.approx(3 / 5)
    assert m.citation_accuracy == pytest.approx(3 / 5)
    # 有答案的：c1、c2、c5；c5 含上下文之外的编号 -> 幻觉
    assert m.hallucination_rate == pytest.approx(1 / 3)
    # c1/c2/c3/c5 正确，c4 误答、c6 执行失败、c7 误拒 -> 4/7
    assert m.refusal_accuracy == pytest.approx(4 / 7)
    # 成功用例 elapsed: 10,20,30,40,50,60；nearest-rank 95 -> 60
    assert m.p95_latency_ms == pytest.approx(60.0)


def test_bad_cases_include_failures():
    cases, runs = _dataset()
    m = compute_metrics(runs, cases)
    bad_ids = {c.case_id for c in m.bad_cases}
    assert bad_ids == {"c2", "c4", "c5", "c6", "c7"}
    assert {c.case_id for c in m.case_evals if c.passed} == {"c1", "c3"}


def test_llm_judge_layer_optional():
    cases = [EvalCase("c1", "基础", "q1", expected_sources=["GB/T 19001-2016"])]
    runs = [_run("c1", "依据 GB/T 19001-2016。", [_doc("GB/T 19001-2016")])]

    without = compute_metrics(runs, cases)
    assert without.hallucination_rate == 0.0
    assert without.bad_cases == []

    with_judge = compute_metrics(runs, cases, judge=lambda case, run: True)
    assert with_judge.hallucination_rate == 1.0
    assert [c.case_id for c in with_judge.bad_cases] == ["c1"]


def test_missing_case_runs_raises():
    cases = [EvalCase("c1", "基础", "q1")]
    with pytest.raises(MetricsError):
        compute_metrics([], cases)


def test_empty_denominators_return_zero():
    cases = [EvalCase("r1", "拒答", "q1", should_refuse=True)]
    runs = [_run("r1", None)]
    m = compute_metrics(runs, cases)
    assert m.recall_at_k == 0.0
    assert m.context_precision == 0.0
    assert m.citation_accuracy == 0.0
    assert m.hallucination_rate == 0.0
    assert m.refusal_accuracy == 1.0
