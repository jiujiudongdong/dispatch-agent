"""The fast path saves generation, never provenance, risk routing or final review."""

import json
from dataclasses import replace
from unittest.mock import Mock

import httpx
import pytest

from agentkit.common.config import RunConfig
from agentkit.common.result import RetrievalResult
from app.graph.agent_state import initial_state
from app.graph.builder import build_graph, graph_config
from app.llm import OllamaLLM
from app.nodes import excerpts
from app.nodes.generate_node import generate_node
from app.nodes.intent_node import intent_node
from app.nodes.verify_node import verify_node

CONFIG = RunConfig(
    ranked_excerpts=True,
    extractive_first=True,
    local_retrieval=True,
    retrieval_first=True,
    structured_output=True,
    brief_verification=True,
    quote_selection=False,
    model_name="router",
    verification_model="judge",
    ollama_base_url="http://localhost:11434/v1",
)


@pytest.fixture
def state(monkeypatch):
    monkeypatch.setattr(excerpts, "rerank", lambda part, candidates: [0, 10])
    parts = ["如何恢复数据？", "历史版保留多久？"]
    return {
        **initial_state("".join(parts), trace_id="excerpts"),
        "query_parts": parts,
        "docs": [
            {
                "content": "历史版保留三天。",
                "metadata": {"file": "history.md", "parts": [1, 2], "primary_parts": [2]},
            },
            {
                "content": "文档前言。先停止写入。选择快照。确认恢复。",
                "metadata": {"file": "restore.md", "parts": [1, 2], "primary_parts": [1]},
            },
        ],
    }


def test_graph_keeps_global_labels_and_makes_only_two_model_calls(state, monkeypatch):
    class Retriever:
        parts = state["query_parts"]

        def __call__(self, *args, **kwargs):
            return [RetrievalResult(**doc, score=1) for doc in state["docs"]]

    requests = []

    def post(url, **kwargs):
        requests.append(kwargs["json"])
        reply = json.dumps("普通") if len(requests) == 1 else "[true,true]"
        return httpx.Response(
            200, json={"response": reply, "done_reason": "stop"}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx, "post", post)
    llm = OllamaLLM(CONFIG)
    result = build_graph(llm, CONFIG, retriever=Retriever()).invoke(
        initial_state(state["question"], trace_id="excerpts"), graph_config("excerpts")
    )
    assert result["verify_passed"] and result["route"] == "done"
    assert result["intent"]["confidence"] is None
    assert result["citations"] == ["[2]", "[1]"]
    assert "问题 1 [2]" in result["answer"] and "问题 2 [1]" in result["answer"]
    assert "文档前言" not in result["answer"]
    assert "「先停止写入。」\n「选择快照。」\n「确认恢复。」" in result["answer"]
    assert [call["stage"] for call in llm.calls] == ["intent", "verify"]
    route, judge = requests
    assert route["model"] == "router" and set(route["format"]["enum"]) == {"普通", "转人工"}
    assert judge["model"] == "judge"
    assert judge["format"] == {
        "type": "array",
        "items": {"type": "boolean"},
        "minItems": 2,
        "maxItems": 2,
    }
    assert state["question"] in judge["prompt"]
    assert "☆文档前言。\n★先停止写入。\n★选择快照。\n★确认恢复。" in judge["prompt"]
    assert "★历史版保留三天。" in judge["prompt"]


@pytest.mark.parametrize("raw", [json.dumps("转人工"), '"不确定"', "普通", "{}", None, ["普通"]])
def test_risk_routing_fails_closed(state, raw):
    model = Mock(spec=OllamaLLM)
    model.route_label.return_value = raw
    result = intent_node(state, llm=model, run_config=CONFIG)
    assert result["risk"] == "high" and result["intent"]["intent"] == "human_required"


def test_hard_policy_precedes_model_routing():
    model = Mock(spec=OllamaLLM)
    result = intent_node({"question": "调取他人住址"}, llm=model, run_config=CONFIG)
    assert result["risk"] == "high"
    model.route_label.assert_not_called()


@pytest.mark.parametrize(
    "votes",
    [
        "[true]",
        "[true,true,true]",
        "[true,false]",
        "[true,1]",
        '["true",true]',
        "true",
        "[true,",
        None,
        [True, True],
    ],
)
def test_each_answer_requires_one_literal_true_vote(state, votes):
    model = Mock(spec=OllamaLLM)
    model.judge_excerpts.return_value = votes
    generated = generate_node(state, llm=model, run_config=CONFIG)
    reviewed = verify_node(state | generated, llm=model, run_config=CONFIG)
    assert not reviewed["verify_passed"] and reviewed["route"] == "retry"
    assert reviewed["retry_count"] == 1
    model.judge_excerpts.assert_called_once()
    assert excerpts.draft(state | reviewed, CONFIG, model) is None


@pytest.mark.parametrize(
    "update",
    [
        lambda s: s.update(answer=s["answer"] + "推测结论。"),
        lambda s: s.update(citations=["[1]", "[2]"]),
        lambda s: s["docs"][0].update(content="历史版保留十天。"),
        lambda s: s["docs"][0]["metadata"].update(primary_parts=[]),
        lambda s: s["history"][-1].update(windows=[(2, 1), (2, 1)]),
        lambda s: s["history"][-1].update(windows=[(2, -1), (1, 0)]),
        lambda s: s["history"][-1].update(windows=[(2, 1), (True, 0)]),
    ],
)
def test_tampered_answer_or_selection_rejected_before_model(state, update):
    model = Mock(spec=OllamaLLM)
    generated = state | generate_node(state, llm=model, run_config=CONFIG)
    update(generated)
    result = verify_node(generated, llm=model, run_config=CONFIG)
    assert not result["verify_passed"] and result["route"] == "retry"
    model.judge_excerpts.assert_not_called()
    model.assert_not_called()


@pytest.mark.parametrize(
    "update",
    [
        lambda s: s.update(query_parts=["比较两个版本的区别", s["query_parts"][1]]),
        lambda s: s.update(query_parts=["请查 A123 的恢复条件", s["query_parts"][1]]),
        lambda s: s["docs"][1]["metadata"].update(primary_parts=[1, 2]),
        lambda s: s["docs"][0].update(content="★引用伪标记。"),
        lambda s: s["docs"][0].update(content="伪造来源 [2]。"),
        lambda s: s["docs"][0].update(content="过长" * 51),
        lambda s: s["docs"][0].update(content=("长" * 95 + "。") * 10),
    ],
)
def test_ambiguous_or_oversized_excerpts_decline_fast_path(state, update):
    update(state)
    assert excerpts.draft(state, CONFIG, Mock(spec=OllamaLLM)) is None


@pytest.mark.parametrize("logits", [[1], [0, float("nan")], [float("inf"), 2]])
def test_invalid_rerank_scores_keep_regular_generation(state, logits, monkeypatch):
    monkeypatch.setattr(excerpts, "rerank", lambda *args: logits)
    model = Mock(spec=OllamaLLM)
    model.answer_one.return_value = json.dumps({"citations": ["[2]"], "answer": "先停止写入。"})
    state.update(query_parts=state["query_parts"][:1], question=state["query_parts"][0])
    regular = generate_node(state, llm=model, run_config=CONFIG)
    assert regular["answer"] == "先停止写入。" and regular["route"] == "verify"
    model.answer_one.assert_called_once()


def test_single_question_declined_by_judge_gets_one_retry_then_original_text(state):
    state.update(query_parts=[state["query_parts"][0]], question=state["query_parts"][0])
    state["docs"] = state["docs"][1:]
    state["docs"][0]["metadata"].update(parts=[1])
    model = Mock(spec=OllamaLLM)
    model.judge_excerpts.return_value = "[false]"
    model.answer_one.return_value = json.dumps({"citations": ["[1]"], "answer": "不可靠的答案。"})
    model.return_value = '{"pass":false}'
    state.update(generate_node(state, llm=model, run_config=CONFIG))
    assert "案例原文摘答" in state["answer"]
    state.update(verify_node(state, llm=model, run_config=CONFIG))
    assert state["route"] == "retry"
    state.update(generate_node(state, llm=model, run_config=CONFIG))
    model.answer_one.assert_called_once()
    result = verify_node(state, llm=model, run_config=CONFIG)
    assert result["degraded"] and result["route"] == "done" and not result["verify_passed"]
    assert result["answer"] == state["docs"][0]["content"] and not result["citations"]
    model.judge_excerpts.assert_called_once()


@pytest.mark.parametrize(
    "config",
    [
        replace(CONFIG, ranked_excerpts=False),
        replace(CONFIG, local_retrieval=False),
        replace(CONFIG, structured_output=False),
        replace(CONFIG, brief_verification=False),
        replace(CONFIG, quote_selection=True),
    ],
)
def test_fast_path_respects_configuration(state, config):
    assert excerpts.draft(state, config, Mock(spec=OllamaLLM)) is None


def test_numbered_first_sentence_and_adjacent_exception_are_preserved(state, monkeypatch):
    state["docs"][1]["content"] = "HTTP500 时须暂停写入。选择快照。确认恢复。例外是只读副本。"
    monkeypatch.setattr(excerpts, "rerank", lambda *args: [5, 0])
    model = Mock(spec=OllamaLLM)
    model.judge_excerpts.return_value = "[true,true]"
    result = state | generate_node(state, llm=model, run_config=CONFIG)
    assert "HTTP500 时须暂停写入。" in result["answer"] and "例外是只读副本。" in result["answer"]
    assert verify_node(result, llm=model, run_config=CONFIG)["verify_passed"]
    assert "★例外是只读副本。" in model.judge_excerpts.call_args.args[0]


def test_multi_retry_reviews_expanded_context_once(state):
    model = Mock(spec=OllamaLLM)
    model.judge_excerpts.side_effect = ["[false,true]", "[false,true]"]
    first = generate_node(state, llm=model, run_config=CONFIG)
    state.update(first)
    review = verify_node(state, llm=model, run_config=CONFIG)
    state.update(review | {"history": first["history"] + review["history"]})
    second = generate_node(state, llm=model, run_config=CONFIG)
    assert second["history"][0]["expanded"] and "文档前言" in second["answer"]
    state.update(second)
    result = verify_node(state, llm=model, run_config=CONFIG)
    assert result["degraded"] and not result["citations"]
    assert "★文档前言" in model.judge_excerpts.call_args.args[0]
    assert model.judge_excerpts.call_count == 2
    model.answer_many.assert_not_called()


def test_declined_complete_source_is_not_resubmitted(state):
    model = Mock(spec=OllamaLLM)
    model.judge_excerpts.return_value = "[true,false]"
    first = generate_node(state, llm=model, run_config=CONFIG)
    state.update(first)
    review = verify_node(state, llm=model, run_config=CONFIG)
    state.update(review | {"history": first["history"] + review["history"]})
    assert state["history"][-1]["declined"] == [2]
    assert excerpts.draft(state, CONFIG, model) is None


def test_applicability_decision_retries_with_synthesis(state):
    state["query_parts"][0] = "这份申请应适用哪条退款规则？"
    model = Mock(spec=OllamaLLM)
    model.judge_excerpts.return_value = "[false,true]"
    first = generate_node(state, llm=model, run_config=CONFIG)
    state.update(first)
    review = verify_node(state, llm=model, run_config=CONFIG)
    state.update(review | {"history": first["history"] + review["history"]})
    assert excerpts.draft(state, CONFIG, model) is None
