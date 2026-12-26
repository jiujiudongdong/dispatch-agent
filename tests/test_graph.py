"""graph 全链路测试：Fake LLM 跑通 改写→召回→生成→自检；断网降级；3 次一致；人工确认。"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agentkit.common.config import RunConfig
from app.graph.agent_state import initial_state
from app.graph.builder import build_graph, graph_config
from tests.fakes import FakeLLM, broken_llm, empty_retriever, fake_retriever

CFG = RunConfig()


def _invoke(graph, question: str, session: str) -> dict:
    return graph.invoke(
        initial_state(question, trace_id=f"trace-{session}"),
        graph_config(session),
    )


def test_full_chain_and_node_durations(capsys):
    graph = build_graph(FakeLLM(), CFG, retriever=fake_retriever)
    result = _invoke(graph, "示例问题？", "session-full")

    assert result["answer"] == "依据 GB/T 19001-2016 应满足要求。"
    assert result["citations"] == ["GB/T 19001-2016"]
    assert result["verify_passed"] is True

    nodes = [h["node"] for h in result["history"]]
    assert nodes == ["rewrite", "intent", "retrieve", "generate", "verify"]

    # 打印各节点耗时与 token 估算（验收要求可见）
    lines = [
        f"{h['node']}: {h['elapsed_ms']}ms tokens={h['token_usage']}" for h in result["history"]
    ]
    print("\n节点耗时:\n" + "\n".join(lines))
    assert all("elapsed_ms" in h and "token_usage" in h for h in result["history"])


def test_llm_down_goes_fallback_instead_of_error():
    graph = build_graph(broken_llm, CFG, retriever=fake_retriever)
    result = _invoke(graph, "示例问题？", "session-down")

    assert result["answer"]  # fallback 固定话术，不是异常
    assert result["route"] == "done"
    nodes = [h["node"] for h in result["history"]]
    assert "fallback" in nodes
    assert "generate" in nodes  # 生成阶段失败后转兜底


def test_empty_retrieval_goes_fallback():
    graph = build_graph(FakeLLM(), CFG, retriever=empty_retriever)
    result = _invoke(graph, "示例问题？", "session-empty")
    assert [h["node"] for h in result["history"]][-1] == "fallback"
    assert result["answer"]


def test_verify_retry_then_pass():
    class RetryOnceLLM(FakeLLM):
        def __init__(self) -> None:
            super().__init__()
            self.verify_calls = 0

        def __call__(self, prompt: str) -> str:
            if "[verify]" in prompt:
                self.verify_calls += 1
                if self.verify_calls == 1:
                    return '{"pass": false, "reason": "first fail"}'
                return '{"pass": true, "reason": "ok"}'
            return super().__call__(prompt)

    graph = build_graph(RetryOnceLLM(), CFG, retriever=fake_retriever)
    result = _invoke(graph, "示例问题？", "session-retry")

    assert result["verify_passed"] is True
    generate_count = sum(1 for h in result["history"] if h["node"] == "generate")
    assert generate_count == 2  # 重试了一次生成


def test_three_runs_identical_output():
    graph = build_graph(FakeLLM(), CFG, retriever=fake_retriever)
    outputs = []
    for idx in range(3):
        result = _invoke(graph, "示例问题？", f"session-{idx}")
        outputs.append((result["answer"], tuple(result["citations"]), result["route"]))
    assert outputs[0] == outputs[1] == outputs[2]


def test_high_risk_interrupts_for_human_confirmation():
    llm = FakeLLM(intent='{"intent": "danger_op", "confidence": 0.9, "risk": "high"}')
    graph = build_graph(llm, CFG, retriever=fake_retriever, checkpointer=MemorySaver())
    config = graph_config("session-human")

    result = graph.invoke(initial_state("高风险示例操作？", trace_id="trace-human"), config)
    assert "__interrupt__" in result

    resumed = graph.invoke(Command(resume="approved"), config)
    assert resumed["human_decision"] == "approved"
    assert "human" in [h["node"] for h in resumed["history"]]


def test_retrieval_first_refuses_missing_evidence_without_any_model():
    from agentkit.common.config import RunConfig
    from app.graph.agent_state import initial_state
    from app.graph.builder import build_graph, graph_config

    def fail(_):
        raise AssertionError("no generation when evidence is absent")

    graph = build_graph(fail, RunConfig(retrieval_first=True), retriever=lambda *_args, **_kw: [])
    result = graph.invoke(initial_state("unknown", trace_id="early"), graph_config("early"))
    assert [s["node"] for s in result["history"]] == ["retrieve", "fallback"]


def test_retrieval_first_keeps_high_risk_confirmation():
    from agentkit.common.config import RunConfig
    from app.graph.agent_state import initial_state
    from app.graph.builder import build_graph, graph_config
    from tests.fakes import FakeLLM, fake_retriever

    llm = FakeLLM(intent='{"intent":"decision","confidence":1,"risk":"high"}')
    graph = build_graph(llm, RunConfig(retrieval_first=True), retriever=fake_retriever)
    result = graph.invoke(initial_state("review", trace_id="risk"), graph_config("risk"))
    assert result.get("__interrupt__") or result.get("risk") == "high"
    assert not result.get("answer")
    assert not any(s["node"] == "generate" for s in result["history"])
