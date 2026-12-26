"""Strict evidence summaries for cases with explicit AND/OR source groups."""

from dataclasses import asdict
from statistics import mean


def evidence_summary(metrics):
    rows = [r for r in metrics.case_evals if r.source_recall is not None]
    return {
        "explicit_cases": len(rows),
        "recall_at_5": mean(r.source_recall for r in rows) if rows else None,
        "complete_at_5": mean(float(r.complete) for r in rows) if rows else None,
        "mrr_at_5": mean(r.reciprocal_rank for r in rows) if rows else None,
        "citation_complete": mean(float(r.citation_ok) for r in rows) if rows else None,
        "cases": [asdict(r) for r in metrics.case_evals],
        "definition": "Groups are required jointly. Alternatives within a group are equivalent. One passage can satisfy at most one group. Only five passages are graded.",
    }
