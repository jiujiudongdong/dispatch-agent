"""六项评测指标，口径严格对齐 docs/metrics.md。

- Recall@K / Context Precision / 引用正确率 / 幻觉率 / 拒答正确率 / P95 时延
- 幻觉率两层判定：规则层默认启用，LLM 层通过 judge 参数可选注入
- 输出逐用例 CaseEval（含 passed），供报告层做 BadCase 层级归因
- 异常不吞：输入不匹配（用例与执行记录无法对齐）抛 MetricsError
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from agentkit.common.errors import MetricsError
from agentkit.common.result import RetrievalResult, RunResult
from agentkit.data_platform.chunker import extract_nums
from agentkit.eval_platform.cases import EvalCase
from agentkit.eval_platform.runner import CaseRun

# LLM 层幻觉判定（可选注入）
Judge = Callable[[EvalCase, RunResult], bool]


@dataclass
class CaseEval:
    """单条用例的评测明细。"""

    case_id: str
    category: str
    recall_hit: bool | None
    precision: float | None
    citation_ok: bool | None
    hallucination: bool | None
    refusal_ok: bool
    elapsed_ms: int
    error: str | None
    passed: bool


@dataclass
class MetricsResult:
    """六项指标 + 逐用例明细。"""

    recall_at_k: float
    context_precision: float
    citation_accuracy: float
    hallucination_rate: float
    refusal_accuracy: float
    p95_latency_ms: float
    case_evals: list[CaseEval] = field(default_factory=list)

    @property
    def bad_cases(self) -> list[CaseEval]:
        """不通过清单（含执行失败）。"""
        return [c for c in self.case_evals if not c.passed]


def _is_refused(run: RunResult | None) -> bool:
    if run is None:
        return True
    return run.answer is None or str(run.answer).strip() == ""


def _match_source(source: str, doc: RetrievalResult) -> bool:
    """来源匹配：doc_id 相等/包含、file 相等、nums 包含。"""
    doc_id = doc.doc_id or ""
    if source and (source == doc_id or source in doc_id):
        return True
    if source == str(doc.metadata.get("file", "")):
        return True
    nums = doc.metadata.get("nums") or []
    return source in [str(n) for n in nums]


def _matched_docs(case: EvalCase, run: RunResult) -> list[RetrievalResult]:
    if not case.expected_sources:
        return []
    return [d for d in run.docs if any(_match_source(s, d) for s in case.expected_sources)]


def _rule_hallucinated(run: RunResult) -> bool:
    """规则层：答案中的编号不在召回上下文的编号集合内。"""
    answer_nums = set(extract_nums(run.answer or ""))
    if not answer_nums:
        return False
    allowed: set[str] = set()
    for doc in run.docs:
        allowed.update(str(n) for n in (doc.metadata.get("nums") or []))
        allowed.update(extract_nums(doc.content))
    return bool(answer_nums - allowed)


def _p95(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = math.ceil(0.95 * len(ordered)) - 1
    return float(ordered[max(0, idx)])


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def compute_metrics(
    case_runs: list[CaseRun],
    cases: list[EvalCase],
    *,
    judge: Judge | None = None,
) -> MetricsResult:
    """按 docs/metrics.md 计算六项指标。"""
    run_by_id = {r.case_id: r for r in case_runs}
    missing = [c.case_id for c in cases if c.case_id not in run_by_id]
    if missing:
        raise MetricsError(f"存在未执行的用例: {', '.join(missing[:5])}")

    evals: list[CaseEval] = []
    for case in cases:
        run = run_by_id[case.case_id]

        if run.error is not None or run.result is None:
            evals.append(
                CaseEval(
                    case_id=case.case_id,
                    category=case.category,
                    recall_hit=False if not case.should_refuse else None,
                    precision=0.0 if not case.should_refuse else None,
                    citation_ok=False if not case.should_refuse else None,
                    hallucination=None,
                    refusal_ok=False,
                    elapsed_ms=run.elapsed_ms,
                    error=run.error,
                    passed=False,
                )
            )
            continue

        result = run.result
        refused = _is_refused(result)
        refusal_ok = (case.should_refuse and refused) or (not case.should_refuse and not refused)

        if case.should_refuse:
            evals.append(
                CaseEval(
                    case_id=case.case_id,
                    category=case.category,
                    recall_hit=None,
                    precision=None,
                    citation_ok=None,
                    hallucination=None,
                    refusal_ok=refusal_ok,
                    elapsed_ms=run.elapsed_ms,
                    error=None,
                    passed=refusal_ok,
                )
            )
            continue

        matched = _matched_docs(case, result)
        recall_hit = bool(matched)
        precision = (len(matched) / len(result.docs)) if result.docs else 0.0
        # 旧评测入口以 docs 表示引用集。API 则显式区分召回与最终回答的引用。
        citation_ok = (
            recall_hit
            if result.citations is None
            else any(
                _match_source(citation.strip(), doc)
                for citation in result.citations
                if citation.strip()
                for doc in matched
            )
        )

        hallucination: bool | None = None
        if not refused:
            hallucination = _rule_hallucinated(result)
            if judge is not None and not hallucination:
                hallucination = bool(judge(case, result))

        passed = bool(refusal_ok and recall_hit and citation_ok and (hallucination is False))
        evals.append(
            CaseEval(
                case_id=case.case_id,
                category=case.category,
                recall_hit=recall_hit,
                precision=precision,
                citation_ok=citation_ok,
                hallucination=hallucination,
                refusal_ok=refusal_ok,
                elapsed_ms=run.elapsed_ms,
                error=None,
                passed=passed,
            )
        )

    nonrefuse = [e for e in evals if e.recall_hit is not None]
    answered = [e for e in evals if e.hallucination is not None]
    success = [r for r in case_runs if r.error is None]

    return MetricsResult(
        recall_at_k=_mean([1.0 if e.recall_hit else 0.0 for e in nonrefuse]),
        context_precision=_mean([e.precision for e in nonrefuse if e.precision is not None]),
        citation_accuracy=_mean([1.0 if e.citation_ok else 0.0 for e in nonrefuse]),
        hallucination_rate=_mean([1.0 if e.hallucination else 0.0 for e in answered]),
        refusal_accuracy=_mean([1.0 if e.refusal_ok else 0.0 for e in evals]),
        p95_latency_ms=_p95([r.elapsed_ms for r in success]),
        case_evals=evals,
    )


def compute_category_metrics(
    case_runs: list[CaseRun],
    cases: list[EvalCase],
    *,
    judge: Judge | None = None,
) -> dict[str, MetricsResult]:
    """按 category 分组计算六项指标（键按字母序）。"""
    run_by_id = {r.case_id: r for r in case_runs}
    grouped: dict[str, list[EvalCase]] = {}
    for case in cases:
        grouped.setdefault(case.category, []).append(case)

    result: dict[str, MetricsResult] = {}
    for category in sorted(grouped):
        subset = grouped[category]
        subset_runs = [run_by_id[c.case_id] for c in subset if c.case_id in run_by_id]
        result[category] = compute_metrics(subset_runs, subset, judge=judge)
    return result


def metrics_to_dict(metrics: MetricsResult) -> dict[str, float]:
    """导出六项指标数值（供门禁/JSON 落盘）。"""
    return {
        "recall_at_k": metrics.recall_at_k,
        "context_precision": metrics.context_precision,
        "citation_accuracy": metrics.citation_accuracy,
        "hallucination_rate": metrics.hallucination_rate,
        "refusal_accuracy": metrics.refusal_accuracy,
        "p95_latency_ms": metrics.p95_latency_ms,
    }
