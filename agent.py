from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from nodes import answer_node, codegen_node, evaluate_node, execute_node, retry_node, should_retry


class AgentState(TypedDict, total=False):
    question: str
    csv_path: str
    generated_code: str
    execution_result: Any
    raw_result: Any
    execution_error: str | None
    evaluation: str
    evaluation_reason: str
    final_answer: str
    retry_count: int


def build_agent():
    graph = StateGraph(AgentState)
    graph.add_node("codegen", codegen_node)
    graph.add_node("execute", execute_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("retry", retry_node)
    graph.add_node("respond", answer_node)

    graph.add_edge(START, "codegen")
    graph.add_edge("codegen", "execute")
    graph.add_edge("execute", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        should_retry,
        {
            "retry": "retry",
            "respond": "respond",
        },
    )
    graph.add_edge("retry", "codegen")
    graph.add_edge("respond", END)

    return graph.compile()
