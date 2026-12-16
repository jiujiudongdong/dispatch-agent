"""report 单元测试：报告结构、头部版本记录、BadCase 四层归因。"""

from __future__ import annotations

import time
from datetime import datetime

from agentkit.common.config import RunConfig
from agentkit.common.result import RetrievalResult, RunResult
from agentkit.eval_platform.cases import EvalCase
from agentkit.eval_platform.metrics import compute_metrics
from agentkit.eval_platform.report import attribute_bad_case, render_report, write_report
from agentkit.eval_platform.runner import CaseRun


def _doc(num: str) -> RetrievalResult:
    return RetrievalResult(
        content=f"包含 {num} 的合成正文。",
        score=0.9,
        doc_id=f"doc:{num}",
        metadata={"file": "合成规范.docx", "nums": [num]},
    )


def _run(
    case_id: str,
    answer: str | None,
    docs: list[RetrievalResult] | None = None,
    *,
    error: str | None = None,
) -> CaseRun:
    result = None if error else RunResult(answer=answer, docs=docs or [])
    return CaseRun(case_id=case_id, result=result, error=error, elapsed_ms=10, trace_id="t")


def _dataset():
    cases = [
        EvalCase("c1", "基础", "q1", expected_sources=["GB/T 19001-2016"]),
        EvalCase("c2", "基础", "q2", expected_sources=["GB/T 99999-2020"]),
        EvalCase("c3", "基础", "q3", expected_sources=["GB/T 19001-2016"]),
        EvalCase("c4", "基础", "q4", expected_sources=["GB/T 19001-2016"]),
        EvalCase("c5", "基础", "q5", expected_sources=["GB/T 19001-2016"]),
        EvalCase("r1", "拒答", "q6", should_refuse=True),
        EvalCase("r2", "拒答", "q7", should_refuse=True),
    ]
    runs = [
        _run("c1", "依据 GB/T 19001-2016。", [_doc("GB/T 19001-2016")]),
        _run("c2", "答案。", [_doc("GB/T 19001-2016")]),
        _run("c3", "答案。", []),
        _run("c4", None, [_doc("GB/T 19001-2016")]),
        _run("c5", "依据 GB/T 77777-2022。", [_doc("GB/T 19001-2016")]),
        _run("r1", "不应作答却作答。", [_doc("GB/T 19001-2016")]),
        _run("r2", None, []),
    ]
    return cases, runs


def test_report_structure_and_header():
    cases, runs = _dataset()
    metrics = compute_metrics(runs, cases)
    text = render_report(
        metrics,
        cases,
        runs,
        RunConfig(prompt_version="v3"),
        index_version="v20260101_1200",
        now=datetime(2026, 12, 16, 10, 0, 0),
    )

    assert text.startswith("# spec_qa 评测报告")
    assert "- prompt_version：v3" in text
    assert "- index_version：v20260101_1200" in text
    assert "## 指标总表" in text
    assert "## 分类指标" in text
    assert "## 不通过用例清单" in text
    # 分类指标含两个分类
    assert "| 基础 |" in text
    assert "| 拒答 |" in text


def test_bad_case_layer_attribution():
    cases, runs = _dataset()
    metrics = compute_metrics(runs, cases)
    ev_by_id = {e.case_id: e for e in metrics.case_evals}
    run_by_id = {r.case_id: r for r in runs}
    case_by_id = {c.case_id: c for c in cases}

    def layer(case_id: str) -> str:
        return attribute_bad_case(case_by_id[case_id], run_by_id[case_id], ev_by_id[case_id])

    assert layer("c2") == "召回错"
    assert layer("c3") == "召回为空"
    assert layer("c4") == "答案错"
    assert layer("c5") == "引用错"
    assert layer("r1") == "应拒答未拒答"

    text = render_report(metrics, cases, runs, RunConfig())
    assert "| c2 | 基础 | 召回错 |" in text
    assert "| c3 | 基础 | 召回为空 |" in text
    assert "| c4 | 基础 | 答案错 |" in text
    assert "| c5 | 基础 | 引用错 |" in text
    assert "| r1 | 拒答 | 应拒答未拒答 |" in text


def _read_with_retry(path, attempts: int = 5) -> str:
    """本机安全代理会间歇性拦截文件读取，读失败时短暂重试。"""
    last: Exception | None = None
    for _ in range(attempts):
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            last = exc
            time.sleep(0.2)
    assert last is not None
    raise last


def test_write_report(tmp_path):
    cases, runs = _dataset()
    metrics = compute_metrics(runs, cases)
    out = write_report(metrics, cases, runs, RunConfig(), tmp_path / "reports" / "eval.md")
    assert out.exists()
    content = _read_with_retry(out)
    assert "## 指标总表" in content
    assert "- prompt_version：" in content
