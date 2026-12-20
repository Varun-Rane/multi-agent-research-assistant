"""LangGraph StateGraph construction and compilation for the research workflow."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.graph.nodes import AgentHandlers, build_nodes
from src.graph.routing import (
    route_after_query_understanding,
    route_after_verification,
    route_from_supervisor,
)
from src.graph.state import ResearchState, start_research
from src.utils.logging_config import get_logger

logger = get_logger("graph.workflow")


def build_workflow(
    *,
    handlers: AgentHandlers | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[Any]:
    """Assemble and compile the multi-agent research ``StateGraph``.

    Args:
        handlers: Optional injected node handlers (primarily for mock/unit tests).
        checkpointer: Optional LangGraph checkpointer for thread persistence & HITL.

    Returns:
        Compiled LangGraph application ready for ``.invoke(...)`` or ``.stream(...)``.
    """
    nodes = build_nodes(handlers)
    graph = StateGraph[Any](ResearchState)

    for node_name, node_fn in nodes.items():
        graph.add_node(node_name, node_fn)

    # Entry & Query Understanding
    graph.add_node("start_research", start_research)
    graph.add_edge(START, "start_research")
    graph.add_edge("start_research", "query_understanding")
    graph.add_conditional_edges(
        "query_understanding",
        route_after_query_understanding,
        {
            "clarification_gate": "clarification_gate",
            "research_planner": "research_planner",
        },
    )
    graph.add_edge("clarification_gate", "query_understanding")

    # Planning & Supervised Parallel Dispatch
    graph.add_edge("research_planner", "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        [
            "knowledge_agent",
            "web_research_agent",
            "academic_agent",
            "data_analysis_agent",
            "evidence_collector",
        ],
    )

    # Evidence Collection -> Verification -> Bounded Critic Loop or Report
    for specialist_node in (
        "knowledge_agent",
        "web_research_agent",
        "academic_agent",
        "data_analysis_agent",
    ):
        graph.add_edge(specialist_node, "evidence_collector")

    graph.add_edge("evidence_collector", "verification_agent")
    graph.add_conditional_edges(
        "verification_agent",
        route_after_verification,
        {
            "critic_agent": "critic_agent",
            "report_agent": "report_agent",
        },
    )
    graph.add_edge("critic_agent", "research_planner")
    graph.add_edge("report_agent", END)

    logger.info(
        "Compiled research StateGraph (checkpointer=%s).",
        type(checkpointer).__name__ if checkpointer else "None",
    )
    return graph.compile(checkpointer=checkpointer)
