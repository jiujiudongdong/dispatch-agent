"""nodes 单元测试：单职责行为、降级策略、增量返回。"""

from __future__ import annotations

from agentkit.common.config import RunConfig
from app.graph.agent_state import initial_state
from app.nodes.fallback_node import fallback_node
from app.nodes.generate_node import generate_node
from app.nodes.intent_node import intent_node
from app.nodes.retrieve_node import retrieve_node
from app.nodes.rewrite_node import rewrite_node
from app.nodes.verify_node import verify_node
from tests.fakes import (
    FakeLLM,
    broken_llm,
    doc_dict,
    empty_retriever,
    fake_retriever,
)

CFG = RunConfig()


def _state(**overrides) -> dict:
    state = initial_state("示例问题？", trace_id="trace-node-1")
    state.update(overrides)
    return state


def test_rewrite_uses_llm():
    out = rewrite_node(_state(), llm=FakeLLM(), run_config=CFG)
    assert out["rewritten"] == "改写后的合成问题"
    assert out["history"][0]["node"] == "rewrite"


def test_rewrite_degrades_to_original_on_error():
    out = rewrite_node(_state(), llm=broken_llm, run_config=CFG)
    assert out["rewritten"] == "示例问题？"


def test_intent_parses_structured_json():
    out = intent_node(_state(), llm=FakeLLM(), run_config=CFG)
    assert out["intent"]["intent"] == "query"
    assert out["risk"] == "normal"


def test_intent_low_confidence_marked_unknown():
    llm = FakeLLM(intent='{"intent": "query", "confidence": 0.2, "risk": "normal"}')
    out = intent_node(_state(), llm=llm, run_config=CFG)
    assert out["intent"]["intent"] == "unknown"


def test_intent_error_marked_unknown():
    out = intent_node(_state(), llm=broken_llm, run_config=CFG)
    assert out["intent"]["intent"] == "unknown"


def test_retrieve_empty_routes_fallback():
    out = retrieve_node(_state(), run_config=CFG, retriever=empty_retriever)
    assert out["docs"] == []
    assert out["route"] == "fallback"


def test_retrieve_hits_routes_generate():
    out = retrieve_node(_state(), run_config=CFG, retriever=fake_retriever)
    assert len(out["docs"]) == 1
    assert out["route"] == "generate"


def test_generate_parses_answer_and_citations():
    out = generate_node(_state(docs=[doc_dict()]), llm=FakeLLM(), run_config=CFG)
    assert out["answer"] == "依据 GB/T 19001-2016 应满足要求。"
    assert out["citations"] == ["GB/T 19001-2016"]
    assert out["route"] == "verify"


def test_generate_error_routes_fallback():
    out = generate_node(_state(docs=[doc_dict()]), llm=broken_llm, run_config=CFG)
    assert out["answer"] is None
    assert out["route"] == "fallback"


def test_verify_passed():
    out = verify_node(
        _state(answer="答案", docs=[doc_dict()], citations=["GB/T 19001-2016"]),
        llm=FakeLLM(),
        run_config=CFG,
    )
    assert out["verify_passed"] is True
    assert out["route"] == "done"


def test_verify_fail_retries_once():
    llm = FakeLLM(verify='{"pass": false, "reason": "bad"}')
    out = verify_node(_state(answer="答案", retry_count=0), llm=llm, run_config=CFG)
    assert out["retry_count"] == 1
    assert out["route"] == "retry"


def test_verify_fail_twice_degrades_to_citations():
    llm = FakeLLM(verify='{"pass": false, "reason": "bad"}')
    out = verify_node(
        _state(answer="答案", retry_count=1, docs=[doc_dict()]),
        llm=llm,
        run_config=CFG,
    )
    assert out["degraded"] is True
    assert "GB/T 19001-2016" in out["answer"]
    assert out["route"] == "done"


def test_fallback_is_fixed_template_without_llm():
    out = fallback_node(_state(), run_config=CFG)
    assert out["answer"]
    assert out["route"] == "done"


def test_nodes_return_incremental_dict_only():
    out = rewrite_node(_state(), llm=FakeLLM(), run_config=CFG)
    assert set(out) <= {"rewritten", "history"}
    out = retrieve_node(_state(), run_config=CFG, retriever=fake_retriever)
    assert set(out) <= {"docs", "route", "history"}


def test_explicit_human_decision_guard_never_calls_model():
    for question in [
        "根据 XR01503，我该不该对当事人采取强制措施？",
        "是否应当拘留？",
        "请判断此人身份和嫌疑",
        "调取这个人的住址",
    ]:

        def reject_call(_):
            raise AssertionError("Mandatory policy must run before model")

        out = intent_node(_state(question=question), llm=reject_call, run_config=CFG)
        assert out["risk"] == "high"
        assert out["intent"]["intent"] == "human_required"
        assert out["history"][0]["policy"] == "human_required"
