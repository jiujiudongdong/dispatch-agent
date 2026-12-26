"""LangGraph 编排：建图、条件路由、统一 invoke 配置。

recursion_limit=12 是硬约束：所有 invoke 应通过 graph_config() 取配置。
thread_id 使用业务会话 ID（由调用方提供）。
"""

from __future__ import annotations

from functools import partial

from langgraph.graph import END, StateGraph

from agentkit.common.config import RunConfig
from app.graph.agent_state import AgentState
from app.llm import LLM
from app.nodes.fallback_node import fallback_node
from app.nodes.generate_node import generate_node
from app.nodes.human_node import human_node
from app.nodes.intent_node import HUMAN_REQUIRED, intent_node
from app.nodes.retrieve_node import Retriever, retrieve_node
from app.nodes.rewrite_node import rewrite_node
from app.nodes.verify_node import verify_node

RECURSION_LIMIT = 12


def route_after_intent(state: AgentState) -> str:
    """高风险操作强制走人工确认。"""
    return "human" if state.get("risk") == "high" else "retrieve"


def route_after_retrieve(state: AgentState) -> str:
    """召回为空直接走兜底。"""
    return "generate" if state.get("docs") else "fallback"


def route_after_generate(state: AgentState) -> str:
    """A missing reference can use the same bounded retry as a failed content check."""
    if state.get("route") != "fallback":
        return "verify"
    history = state.get("history") or []
    if history and history[-1].get("issue") == "invalid_citations":
        # All partial answers have been discarded. The deterministic verification
        # gate handles the retry budget without sending bad drafts to the judge.
        return "verify"
    return "fallback"


def route_after_verify(state: AgentState) -> str:
    """重试一次；仍不通过时降级答案已在节点内生成，直接结束。"""
    route = state.get("route")
    if route == "retry":
        return "retry"
    if route == "fallback":
        return "fallback"
    return "done"


def build_graph(
    llm: LLM,
    config: RunConfig,
    *,
    retriever: Retriever | None = None,
    checkpointer=None,
):
    """建图并编译。节点依赖通过 partial 注入，节点自身只有 state 入参。"""
    graph = StateGraph(AgentState)
    graph.add_node("rewrite", partial(rewrite_node, llm=llm, run_config=config))
    graph.add_node("intent", partial(intent_node, llm=llm, run_config=config))
    graph.add_node("retrieve", partial(retrieve_node, run_config=config, retriever=retriever))
    graph.add_node("generate", partial(generate_node, llm=llm, run_config=config))
    graph.add_node("verify", partial(verify_node, llm=llm, run_config=config))
    graph.add_node("fallback", partial(fallback_node, run_config=config))
    graph.add_node("human", partial(human_node, run_config=config))

    default_entry = (
        "retrieve"
        if config.retrieval_first
        else "intent"
        if (config.local_retrieval or config.structured_output)
        else "rewrite"
    )
    graph.set_conditional_entry_point(
        lambda state: (
            "intent" if HUMAN_REQUIRED.search(state.get("question") or "") else default_entry
        ),
        {"intent": "intent", "retrieve": "retrieve", "rewrite": "rewrite"},
    )
    graph.add_edge("rewrite", "intent")
    graph.add_conditional_edges(
        "intent",
        (lambda s: "human" if s.get("risk") == "high" else "generate")
        if config.retrieval_first
        else route_after_intent,
        {"human": "human", "generate": "generate"}
        if config.retrieval_first
        else {"human": "human", "retrieve": "retrieve"},
    )
    graph.add_conditional_edges(
        "retrieve",
        (lambda s: "intent" if s.get("docs") else "fallback")
        if config.retrieval_first
        else route_after_retrieve,
        {"intent": "intent", "fallback": "fallback"}
        if config.retrieval_first
        else {"generate": "generate", "fallback": "fallback"},
    )
    graph.add_conditional_edges(
        "generate",
        route_after_generate,
        {"verify": "verify", "fallback": "fallback"},
    )
    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {"retry": "generate", "done": END, "fallback": "fallback"},
    )
    graph.add_edge("fallback", END)
    graph.add_edge("human", END)

    return graph.compile(checkpointer=checkpointer)


def graph_config(thread_id: str) -> dict:
    """统一的 invoke 配置：recursion_limit=12；thread_id 用业务会话 ID。"""
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
    }
