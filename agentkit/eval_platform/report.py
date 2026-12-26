"""Markdown 评测报告：指标总表 / 分类指标 / 不通过用例清单（含四层归因）。

- 报告头部记录本次 prompt_version 与 index_version
- 每条 BadCase 标注卡在哪一层：召回为空 / 召回错 / 答案错 / 引用错
  （口径见 docs/metrics.md 第 7 节；拒答与执行异常为特例说明）
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from agentkit.common.config import RunConfig
from agentkit.eval_platform.cases import EvalCase
from agentkit.eval_platform.metrics import (
    CaseEval,
    MetricsResult,
    compute_category_metrics,
)
from agentkit.eval_platform.runner import CaseRun

_METRIC_LABELS: tuple[tuple[str, str], ...] = (
    ("recall_at_k", "Recall@K"),
    ("context_precision", "Context Precision"),
    ("citation_accuracy", "引用正确率"),
    ("hallucination_rate", "幻觉率"),
    ("refusal_accuracy", "拒答正确率"),
    ("p95_latency_ms", "P95 时延(ms)"),
)


_P95_KEY = "p95_latency_ms"


def _fmt(key: str, value: float) -> str:
    return f"{value:.0f}" if key == _P95_KEY else f"{value:.2%}"


def attribute_bad_case(case: EvalCase, run: CaseRun, ev: CaseEval) -> str:
    """按 docs/metrics.md 的四层归因；拒答类与执行异常为特例。"""
    if run.error:
        return "执行失败"
    result = run.result
    docs = result.docs if result is not None else []
    answered = bool(result and result.answer and str(result.answer).strip())
    if case.should_refuse:
        return "应拒答未拒答" if answered else "其他"
    if not docs:
        return "召回为空"
    if ev.recall_hit is False:
        return "召回错"
    if not answered:
        return "答案错"
    return "引用错"


def render_report(
    metrics: MetricsResult,
    cases: list[EvalCase],
    case_runs: list[CaseRun],
    config: RunConfig,
    *,
    index_version: str | None = None,
    now: datetime | None = None,
) -> str:
    """渲染 Markdown 报告文本。"""
    category_metrics = compute_category_metrics(case_runs, cases)
    run_by_id = {r.case_id: r for r in case_runs}
    case_by_id = {c.case_id: c for c in cases}

    lines: list[str] = [
        "# spec_qa 评测报告",
        "",
        f"- 生成时间：{(now or datetime.now()).strftime('%Y-%m-%d %H:%M:%S')}",
        f"- prompt_version：{config.prompt_version}",
        f"- index_version：{index_version or '未指定'}",
        f"- 用例总数：{len(cases)}，通过 {len(cases) - len(metrics.bad_cases)}，"
        f"不通过 {len(metrics.bad_cases)}",
        "",
        "## 指标总表",
        "",
        "| 指标 | 数值 |",
        "|------|------|",
    ]
    for key, label in _METRIC_LABELS:
        lines.append(f"| {label} | {_fmt(key, getattr(metrics, key))} |")

    lines += [
        "",
        "## 分类指标",
        "",
        "| 分类 | 用例数 | Recall@K | Context Precision | 引用正确率 | 幻觉率 | 拒答正确率 | P95(ms) |",
        "|------|--------|----------|-------------------|------------|--------|------------|---------|",
    ]
    for category, cat_metrics in category_metrics.items():
        count = sum(1 for c in cases if c.category == category)
        lines.append(
            f"| {category} | {count} "
            f"| {_fmt('recall_at_k', cat_metrics.recall_at_k)} "
            f"| {_fmt('context_precision', cat_metrics.context_precision)} "
            f"| {_fmt('citation_accuracy', cat_metrics.citation_accuracy)} "
            f"| {_fmt('hallucination_rate', cat_metrics.hallucination_rate)} "
            f"| {_fmt('refusal_accuracy', cat_metrics.refusal_accuracy)} "
            f"| {_fmt('p95_latency_ms', cat_metrics.p95_latency_ms)} |"
        )

    from agentkit.eval_platform.evidence_report import evidence_summary

    evidence = evidence_summary(metrics)
    if evidence["explicit_cases"]:
        lines += [
            "",
            "## 多来源证据覆盖",
            "",
            f"显式标注 {evidence['explicit_cases']} 题。按前五段计算，组内为等效来源，组间分别必需，每段最多匹配一组。",
            f"Recall@5 {evidence['recall_at_5']:.2%}，找齐率 {evidence['complete_at_5']:.2%}，MRR@5 {evidence['mrr_at_5']:.4f}。",
            "",
            "| 用例 | 来源召回 | 找齐来源 | 引用覆盖 |",
            "|---|---:|---|---|",
        ]
        for row in metrics.case_evals:
            if row.source_recall is not None:
                lines.append(
                    f"| {row.case_id} | {row.source_recall:.2%} | {row.complete} | {row.citation_ok} |"
                )
    lines += ["", "## 不通过用例清单", ""]
    if not metrics.bad_cases:
        lines.append("无")
    else:
        lines += [
            "| case_id | 分类 | 归因层 | 说明 |",
            "|---------|------|--------|------|",
        ]
        for ev in metrics.bad_cases:
            case = case_by_id[ev.case_id]
            run = run_by_id[ev.case_id]
            layer = attribute_bad_case(case, run, ev)
            detail = ev.error or (
                f"recall={ev.recall_hit}, citation={ev.citation_ok}, "
                f"hallucination={ev.hallucination}"
            )
            lines.append(f"| {ev.case_id} | {ev.category} | {layer} | {detail} |")

    lines.append("")
    return "\n".join(lines)


def write_report(
    metrics: MetricsResult,
    cases: list[EvalCase],
    case_runs: list[CaseRun],
    config: RunConfig,
    out_path: str | Path,
    *,
    index_version: str | None = None,
    now: datetime | None = None,
) -> Path:
    """渲染报告并写入文件，返回文件路径。"""
    text = render_report(
        metrics,
        cases,
        case_runs,
        config,
        index_version=index_version,
        now=now,
    )
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
