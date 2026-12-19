"""Conditional routing functions for the LangGraph multi-agent workflow."""

from __future__ import annotations

from typing import Final, Literal

from langgraph.types import Send

from src.graph.state import ResearchState
from src.utils.logging_config import get_logger

logger = get_logger("graph.routing")

AGENT_NODE_MAP: Final[dict[str, str]] = {
    "knowledge": "knowledge_agent",
    "web": "web_research_agent",
    "academic": "academic_agent",
    "data_analysis": "data_analysis_agent",
}


def route_after_query_understanding(
    state: ResearchState,
) -> Literal["clarification_gate", "research_planner"]:
    """Route to HITL clarification when essential scope is missing."""
    needs_clarification = bool(state.get("needs_clarification", False))
    already_resolved = bool(state.get("human_approved", False))

    if needs_clarification and not already_resolved:
        logger.info("Query requires clarification; routing to clarification_gate.")
        return "clarification_gate"
    return "research_planner"


def route_from_supervisor(state: ResearchState) -> list[Send] | str:
    """Fan out independent specialist agents in parallel using LangGraph ``Send``.

    Falls back directly to ``evidence_collector`` when no valid specialist
    agents are selected.
    """
    selected = state.get("selected_agents") or []
    dispatches: list[Send] = []
    seen_nodes: set[str] = set()

    for agent_key in selected:
        node_name = AGENT_NODE_MAP.get(agent_key)
        if not node_name:
            logger.warning("Ignoring unknown selected agent key: %r", agent_key)
            continue
        if node_name in seen_nodes:
            continue
        seen_nodes.add(node_name)
        dispatches.append(Send(node_name, state))

    if not dispatches:
        logger.info("No specialist agents dispatched; routing directly to evidence_collector.")
        return "evidence_collector"

    logger.info(
        "Supervisor dispatching %d specialist node(s): %s",
        len(dispatches),
        sorted(seen_nodes),
    )
    return dispatches


def route_after_verification(
    state: ResearchState,
) -> Literal["critic_agent", "report_agent"]:
    """Decide whether collected evidence is sufficient or needs a critical review loop.

    Enforces ``max_iterations`` as a strict upper bound so the graph never loops
    indefinitely.
    """
    iteration = int(state.get("research_iteration", 0))
    max_iterations = int(state.get("max_iterations", 3))

    if iteration >= max_iterations:
        logger.info(
            "Reached max_iterations (%d/%d); proceeding to report_agent.",
            iteration,
            max_iterations,
        )
        return "report_agent"

    current_route = str(state.get("current_route", "")).lower()
    if current_route in {"sufficient", "report", "complete"}:
        return "report_agent"

    unsupported = state.get("unsupported_claims") or []
    contradictions = state.get("contradictions") or []
    verified = state.get("verified_claims") or []

    if current_route == "needs_more_research" or unsupported or contradictions or not verified:
        logger.info(
            "Evidence insufficient (verified=%d, unsupported=%d, contradictions=%d); "
            "routing to critic_agent (iteration %d/%d).",
            len(verified),
            len(unsupported),
            len(contradictions),
            iteration,
            max_iterations,
        )
        return "critic_agent"

    return "report_agent"
