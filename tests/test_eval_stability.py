"""评测稳定性：同一测试集连跑 3 次，六项指标必须完全一致（不放宽断言）。

上一轮 p95 依赖真实 wall-clock，导致跨次抖动——根因是计时源不可控。
修复方式：run_cases 支持注入 clock，本测试注入确定性递增时钟，
使 elapsed_ms 完全可复现；其余指标本身由数据驱动、无随机性。
"""

from __future__ import annotations

import itertools
import re

from agentkit.common.config import RunConfig
from agentkit.common.result import RetrievalResult, RunResult
from agentkit.eval_platform.cases import EvalCase
from agentkit.eval_platform.metrics import compute_metrics, metrics_to_dict
from agentkit.eval_platform.runner import run_cases

NUM_RE = re.compile(r"GB/T \d+-\d+")


def _fixed_clock():
    """每调用一次前进 1 秒：elapsed_ms 恒为 1000，跨轮完全一致。"""
    counter = itertools.count()
    return lambda: float(next(counter))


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
    if question.startswith("无法回答"):
        return RunResult(answer=None, trace_id=config.trace_id)
    match = NUM_RE.search(question)
    assert match, question
    num = match.group(0)
    if "99999" in num:
        return RunResult(answer="无关答案。", docs=[_doc("OTHER 1-2000")])
    return RunResult(answer=f"依据 {num} 的要求执行。", docs=[_doc(num)])


def test_three_runs_produce_identical_metrics():
    cases = _build_cases()
    snapshots: list[dict[str, float]] = []
    bad_lists: list[set[str]] = []

    for _ in range(3):
        runs = run_cases(cases, _fake_entry, RunConfig(), clock=_fixed_clock())
        metrics = compute_metrics(runs, cases)
        snapshots.append(metrics_to_dict(metrics))
        bad_lists.append({c.case_id for c in metrics.bad_cases})

    assert snapshots[0] == snapshots[1] == snapshots[2]
    assert bad_lists[0] == bad_lists[1] == bad_lists[2] == {"c30"}
