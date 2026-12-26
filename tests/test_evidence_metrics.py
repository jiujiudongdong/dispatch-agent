"""Strict multi-source grading and citation resolution independent of model quality."""

import json

import pytest

from agentkit.common.errors import EvalCaseError
from agentkit.common.result import RetrievalResult, RunResult
from agentkit.eval_platform.cases import EvalCase, load_cases_from_json
from agentkit.eval_platform.evidence_report import evidence_summary
from agentkit.eval_platform.metrics import compute_metrics, group_coverage
from agentkit.eval_platform.runner import CaseRun


def doc(code):
    return RetrievalResult("sample", 0.9, code, {"file": "shared.pdf", "nums": [code]})


def grade(docs, citations, answer="supported"):
    case = EvalCase("c", "cross", "question", source_groups=[["A", "A2"], ["B"]])
    run = CaseRun("c", RunResult(answer=answer, docs=docs, citations=citations), None, 10, "trace")
    return compute_metrics([run], [case])


def test_partial_coverage_cannot_pass_and_alternatives_can():
    partial = grade([doc("A2")], ["[1]"])
    assert partial.recall_at_k == 0.5
    assert not partial.case_evals[0].passed and partial.citation_accuracy == 0
    full = grade([doc("A2"), doc("B")], ["[1]", "[2]"])
    assert full.recall_at_k == 1 and not full.bad_cases
    s = evidence_summary(full)
    assert s["complete_at_5"] == 1 and s["mrr_at_5"] == 1


def test_one_passage_does_not_fill_two_groups():
    assert group_coverage([["A"], ["A"]], [doc("A")])[0] == 0.5
    assert group_coverage([["A", "B"], ["A"]], [doc("A"), doc("B")])[0] == 1


@pytest.mark.parametrize("refs", [["[1]"], ["[6]"], ["[1]", "bad"], ["shared.pdf"]])
def test_missing_unknown_out_of_range_ambiguous_citations_fail(refs):
    result = grade([doc("A"), doc("B")], refs)
    assert result.recall_at_k == 1 and result.citation_accuracy == 0
    assert not result.case_evals[0].passed


def test_prefix_and_sixth_passage_do_not_match():
    assert grade([doc("A-suffix"), doc("B")], ["[1]", "[2]"]).recall_at_k == 0.5
    assert (
        grade([doc("A")] + [doc("irrelevant")] * 4 + [doc("B")], ["[1]", "[6]"]).recall_at_k == 0.5
    )


def test_execution_error_is_not_a_correct_refusal():
    case = EvalCase("c", "negative", "q", should_refuse=True)
    run = CaseRun("c", None, "RuntimeError", 10, "trace")
    assert compute_metrics([run], [case]).refusal_accuracy == 0


@pytest.mark.parametrize("groups", [[[]], ["A"], [[""]], [["A", None]]])
def test_bad_source_groups_fail_before_execution(tmp_path, groups):
    p = tmp_path / "cases.json"
    p.write_text(
        json.dumps([{"case_id": "c", "category": "a", "question": "q", "source_groups": groups}])
    )
    with pytest.raises(EvalCaseError):
        load_cases_from_json(p)


def test_error_and_refusal_in_denominators():
    case = EvalCase("c", "cross", "q", source_groups=[["A"], ["B"]])
    error = compute_metrics([CaseRun("c", None, "failure", 10, "trace")], [case])
    assert evidence_summary(error)["recall_at_5"] == 0
    assert not grade([doc("A"), doc("B")], [], answer=None).case_evals[0].passed


def test_numbered_citations_work_with_legacy_file_labels():
    case = EvalCase("c", "legacy", "q", expected_sources=["shared.pdf"])
    run = CaseRun(
        "c", RunResult(answer="supported", docs=[doc("A")], citations=["[1]"]), None, 10, "trace"
    )
    assert compute_metrics([run], [case]).citation_accuracy == 1


def test_label_only_metadata_requires_exact_equality():
    # New grading does not grant a code-prefix match.
    assert grade([doc("A2-extra"), doc("B")], ["[1]", "[2]"]).recall_at_k == 0.5


def test_duplicate_returned_passage_cannot_fill_two_groups():
    repeated = doc("A")
    assert group_coverage([["A"], ["A"]], [repeated, repeated])[0] == 0.5
