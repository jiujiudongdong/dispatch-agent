"""评测链路端到端：30 条合成用例跑批 + 六项指标 + 必失败用例归入不通过清单。"""

from __future__ import annotations

import re

from agentkit.common.config import RunConfig
from agentkit.common.result import RetrievalResult, RunResult
from agentkit.eval_platform.cases import EvalCase, category_stats
from agentkit.eval_platform.metrics import compute_metrics
from agentkit.eval_platform.runner import run_cases

NUM_RE = re.compile(r"GB/T \d+-\d+")


def _doc(num: str) -> RetrievalResult:
    return RetrievalResult(
        content=f"包含 {num} 的合成正文。",
        score=0.9,
        doc_id=f"doc:{num}",
        metadata={"file": "合成规范.docx", "nums": [num]},
    )


def _build_cases() -> list[EvalCase]:
    cases: list[EvalCase] = []
    for i in range(1, 29):
        num = f"GB/T {10000 + i}-2020"
        cases.append(EvalCase(f"c{i:02d}", "基础", f"查询 {num} 的要求？", expected_sources=[num]))
    cases.append(EvalCase("c29", "拒答", "无法回答的合成问题？", should_refuse=True))
    cases.append(
        EvalCase(
            "c30",
            "必失败",
            "查询 GB/T 99999-2099 的要求？",
            expected_sources=["GB/T 99999-2099"],
        )
    )
    return cases


def _fake_entry(question: str, config: RunConfig) -> RunResult:
    """Fake 被测入口：正常用例返回匹配来源；必失败用例返回无关来源。"""
    if question.startswith("无法回答"):
        return RunResult(answer=None, trace_id=config.trace_id)
    match = NUM_RE.search(question)
    assert match, f"合成用例问题应含编号: {question}"
    num = match.group(0)
    if "99999" in num:
        return RunResult(
            answer="无关答案。",
            docs=[_doc("OTHER 1-2000")],
            trace_id=config.trace_id,
        )
    return RunResult(
        answer=f"依据 {num} 的要求执行。",
        docs=[_doc(num)],
        trace_id=config.trace_id,
    )


def test_pipeline_30_cases_six_metrics_and_bad_case():
    cases = _build_cases()
    assert len(cases) == 30
    assert category_stats(cases) == {"基础": 28, "拒答": 1, "必失败": 1}

    runs = run_cases(cases, _fake_entry, RunConfig())
    assert len(runs) == 30
    assert all(r.error is None for r in runs)
    assert len({r.trace_id for r in runs}) == 30  # 每条独立 trace_id

    metrics = compute_metrics(runs, cases)

    for value in (
        metrics.recall_at_k,
        metrics.context_precision,
        metrics.citation_accuracy,
        metrics.hallucination_rate,
        metrics.refusal_accuracy,
        metrics.p95_latency_ms,
    ):
        assert isinstance(value, float)

    # 非拒答 29 条，命中 28 条（必失败用例未命中）
    assert metrics.recall_at_k == 28 / 29
    assert metrics.context_precision == 28 / 29
    assert metrics.citation_accuracy == 28 / 29
    assert metrics.hallucination_rate == 0.0
    assert metrics.refusal_accuracy == 1.0

    bad_ids = {c.case_id for c in metrics.bad_cases}
    assert bad_ids == {"c30"}
