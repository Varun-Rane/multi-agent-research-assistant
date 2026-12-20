"""LangGraph node wrappers and failure handling."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from langgraph.types import interrupt

from src.graph.state import ResearchState
from src.utils.logging_config import get_logger

logger = get_logger("graph.nodes")

AgentHandler = Callable[[ResearchState], dict[str, Any]]


class GraphNode(Protocol):
    """LangGraph accepts a node with a named state parameter."""

    def __call__(self, state: ResearchState) -> dict[str, Any]: ...


@dataclass(frozen=True)
class AgentHandlers:
    """Optional dependency-injected handlers for testing or custom overrides."""

    query_understanding: AgentHandler | None = None
    research_planner: AgentHandler | None = None
    supervisor: AgentHandler | None = None
    knowledge: AgentHandler | None = None
    web: AgentHandler | None = None
    academic: AgentHandler | None = None
    data_analysis: AgentHandler | None = None
    verification: AgentHandler | None = None
    critic: AgentHandler | None = None
    report: AgentHandler | None = None


def _resolve_handler(injected: AgentHandler | None, module_name: str) -> AgentHandler:
    if injected is not None:
        return injected

    def run(state: ResearchState) -> dict[str, Any]:
        # Resolve inside the error boundary. A missing specialist is a failure,
        # never a reason to manufacture a source or a successful verification.
        return importlib.import_module(f"src.agents.{module_name}").run(state)

    return run


def _safe_execute(
    agent_name: str,
    handler: AgentHandler,
    state: ResearchState,
) -> dict[str, Any]:
    """Execute a node handler safely, capturing errors into ``ResearchState``."""
    try:
        logger.debug("Executing node '%s'.", agent_name)
        result = handler(state)
        if not isinstance(result, dict):
            raise TypeError(f"Node '{agent_name}' returned {type(result).__name__}, expected dict.")
        if agent_name == "report" and not str(result.get("final_answer") or "").strip():
            raise ValueError("Report is empty.")
        return result
    except Exception as exc:
        kind = type(exc).__name__
        logger.error("Node '%s' failed (%s).", agent_name, kind)
        message = f"The {agent_name} agent failed ({kind})."
        update: dict[str, Any] = {
            "errors": [{"agent": agent_name, "error_type": kind, "message": message}],
            "agent_execution_results": [
                {"agent": agent_name, "status": "failed", "reason": message}
            ],
        }
        if agent_name == "research_planner":
            update["research_plan"] = []
        elif agent_name == "supervisor":
            update["selected_agents"] = []
        elif agent_name == "verification":
            update.update(verified_claims=[], current_route="report")
        elif agent_name == "critic":
            # A failing critic must still consume one attempt.
            update["research_iteration"] = int(state.get("research_iteration", 0)) + 1
        elif agent_name == "report":
            update.update(completion_status="failed", final_answer=message, report_artifacts={})
        return update


def build_nodes(handlers: AgentHandlers | None = None) -> dict[str, GraphNode]:
    """Construct the mapping of LangGraph node names to node callables."""
    h = handlers or AgentHandlers()

    def agent(name: str, module: str) -> GraphNode:
        handler = _resolve_handler(getattr(h, name), module)
        return lambda state: _safe_execute(name, handler, state)

    def clarification_gate_node(state: ResearchState) -> dict[str, Any]:
        questions = state.get("clarification_questions") or []
        if state.get("requires_human_approval"):
            user_response = interrupt(
                {
                    "type": "clarification_required",
                    "questions": questions,
                    "original_query": state.get("user_query", ""),
                }
            )
            clarified = str(user_response or "").strip()
            updated_query = (
                f"{state.get('user_query', '')}\nClarification: {clarified}".strip()
                if clarified
                else state.get("user_query", "")
            )
            return {
                "user_query": updated_query,
                "needs_clarification": False,
                "human_approved": True,
                "completion_status": "planning",
            }
        return {
            "needs_clarification": False,
            "human_approved": True,
            "completion_status": "planning",
        }

    def evidence_collector_node(state: ResearchState) -> dict[str, Any]:
        extracted_sources: list[dict[str, Any]] = []
        for bucket in (
            state.get("rag_evidence") or [],
            state.get("web_evidence") or [],
            state.get("academic_evidence") or [],
            state.get("data_analysis_results") or [],
        ):
            for item in bucket:
                if isinstance(item, dict) and isinstance(item.get("source"), dict):
                    extracted_sources.append(item["source"])

        logger.info(
            "Evidence collector aggregated: rag=%d web=%d academic=%d data=%d.",
            len(state.get("rag_evidence") or []),
            len(state.get("web_evidence") or []),
            len(state.get("academic_evidence") or []),
            len(state.get("data_analysis_results") or []),
        )
        update: dict[str, Any] = {"completion_status": "verifying"}
        if extracted_sources:
            update["sources"] = extracted_sources
        return update

    return {
        "query_understanding": agent("query_understanding", "query_understanding"),
        "clarification_gate": clarification_gate_node,
        "research_planner": agent("research_planner", "research_planner"),
        "supervisor": agent("supervisor", "supervisor"),
        "knowledge_agent": agent("knowledge", "knowledge_agent"),
        "web_research_agent": agent("web", "web_research_agent"),
        "academic_agent": agent("academic", "academic_agent"),
        "data_analysis_agent": agent("data_analysis", "data_analysis_agent"),
        "evidence_collector": evidence_collector_node,
        "verification_agent": agent("verification", "verification_agent"),
        "critic_agent": agent("critic", "critic_agent"),
        "report_agent": agent("report", "report_agent"),
    }
