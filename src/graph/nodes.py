"""LangGraph node wrappers, safe error handling, and default deterministic handlers."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langgraph.types import interrupt

from src.graph.state import ResearchState
from src.utils.logging_config import get_logger

logger = get_logger("graph.nodes")

AgentHandler = Callable[[ResearchState], dict[str, Any]]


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


def _load_agent_callable(module_path: str) -> AgentHandler | None:
    """Return ``module.run`` if the agent module defines it, otherwise ``None``."""
    try:
        module = importlib.import_module(module_path)
    except Exception:
        logger.exception("Failed importing agent module %s", module_path)
        return None
    candidate = getattr(module, "run", None)
    return candidate if callable(candidate) else None


def _resolve_handler(
    injected: AgentHandler | None,
    module_path: str,
    fallback: AgentHandler,
) -> AgentHandler:
    if injected is not None:
        return injected
    discovered = _load_agent_callable(module_path)
    return discovered if discovered is not None else fallback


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
            raise TypeError(
                f"Node '{agent_name}' returned {type(result).__name__}, expected dict."
            )
        return result
    except Exception as exc:
        logger.exception("Node '%s' failed: %s", agent_name, exc)
        return {
            "errors": [
                {
                    "agent": agent_name,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            ],
            "agent_execution_results": [
                {"agent": agent_name, "status": "failed", "error": str(exc)}
            ],
        }


# ---------------------------------------------------------------------------
# Default deterministic Milestone-2 handlers (replaced as agents are built)
# ---------------------------------------------------------------------------

def _default_query_understanding(state: ResearchState) -> dict[str, Any]:
    query = state.get("user_query", "").strip()
    is_too_vague = len(query) < 3
    return {
        "structured_query": {
            "raw_query": query,
            "intent": "exploratory_survey",
            "domain": "general",
            "entities": [],
            "constraints": {},
        },
        "needs_clarification": is_too_vague,
        "clarification_questions": (
            ["Please provide a specific research topic or question."] if is_too_vague else []
        ),
        "completion_status": "awaiting_clarification" if is_too_vague else "planning",
    }


def _default_research_planner(state: ResearchState) -> dict[str, Any]:
    query = state.get("user_query", "")
    docs = state.get("uploaded_documents") or []
    tasks: list[dict[str, Any]] = [
        {
            "task_id": "task_web_1",
            "description": f"Gather web background for: {query}",
            "agent": "web",
            "dependencies": [],
            "can_run_parallel": True,
            "expected_output": "Relevant web articles with URLs.",
            "status": "pending",
        },
        {
            "task_id": "task_academic_1",
            "description": f"Search academic literature for: {query}",
            "agent": "academic",
            "dependencies": [],
            "can_run_parallel": True,
            "expected_output": "Relevant papers and abstracts.",
            "status": "pending",
        },
    ]

    has_docs = any(
        str(d.get("file_type", "")).lower() in {"pdf", "txt", "md"} for d in docs
    )
    has_tables = any(
        str(d.get("file_type", "")).lower() in {"csv", "xlsx", "xls"} for d in docs
    )

    if has_docs:
        tasks.append(
            {
                "task_id": "task_knowledge_1",
                "description": f"Retrieve evidence from uploaded documents for: {query}",
                "agent": "knowledge",
                "dependencies": [],
                "can_run_parallel": True,
                "expected_output": "Document chunks with page citations.",
                "status": "pending",
            }
        )
    if has_tables:
        tasks.append(
            {
                "task_id": "task_data_1",
                "description": f"Analyze uploaded tabular datasets for: {query}",
                "agent": "data_analysis",
                "dependencies": [],
                "can_run_parallel": True,
                "expected_output": "Summary statistics and comparisons.",
                "status": "pending",
            }
        )

    return {
        "research_plan": tasks,
        "completion_status": "planning",
    }


def _default_supervisor(state: ResearchState) -> dict[str, Any]:
    plan = state.get("research_plan") or []
    selected: list[str] = []
    for task in plan:
        if task.get("status", "pending") == "completed":
            continue
        agent = str(task.get("agent", "")).strip()
        if agent and agent not in selected:
            selected.append(agent)

    return {
        "selected_agents": selected,
        "current_route": "dispatch" if selected else "evidence_collector",
        "completion_status": "researching",
    }


def _default_specialist(agent_key: str, evidence_field: str) -> AgentHandler:
    def _runner(state: ResearchState) -> dict[str, Any]:
        query = state.get("user_query", "")
        source_id = f"stub_{agent_key}_1"
        return {
            evidence_field: [
                {
                    "source_id": source_id,
                    "agent": agent_key,
                    "summary": f"Stub {agent_key} finding for '{query}'.",
                    "is_stub": True,
                }
            ],
            "sources": [
                {
                    "source_id": source_id,
                    "title": f"Stub {agent_key} source",
                    "type": agent_key,
                    "is_stub": True,
                }
            ],
            "agent_execution_results": [
                {"agent": agent_key, "status": "completed", "is_stub": True}
            ],
        }

    return _runner


def _default_verification(state: ResearchState) -> dict[str, Any]:
    collected = (
        list(state.get("rag_evidence") or [])
        + list(state.get("web_evidence") or [])
        + list(state.get("academic_evidence") or [])
        + list(state.get("data_analysis_results") or [])
    )
    verified = [
        {
            "claim": item.get("summary", "Collected evidence item"),
            "status": "verified",
            "source_ids": [item.get("source_id", "unknown")],
        }
        for item in collected
    ]
    return {
        "verified_claims": verified,
        "unsupported_claims": [],
        "contradictions": [],
        "current_route": "sufficient" if verified else "needs_more_research",
        "completion_status": "verifying",
    }


def _default_critic(state: ResearchState) -> dict[str, Any]:
    next_iter = int(state.get("research_iteration", 0)) + 1
    return {
        "research_iteration": next_iter,
        "critic_feedback": {
            "iteration": next_iter,
            "gaps": [
                c.get("claim", "Unspecified gap")
                for c in (state.get("unsupported_claims") or [])
            ],
            "recommendation": "Refine search queries for missing or conflicting evidence.",
        },
        "completion_status": "reviewing",
    }


def _default_report(state: ResearchState) -> dict[str, Any]:
    query = state.get("user_query", "")
    verified = state.get("verified_claims") or []
    sources = state.get("sources") or []
    lines = [
        f"# Research Report: {query}",
        "",
        "## Verified Findings",
    ]
    if verified:
        for claim in verified:
            refs = ", ".join(str(sid) for sid in claim.get("source_ids", []))
            lines.append(f"- {claim.get('claim', '')} [{refs}]")
    else:
        lines.append("- No verified claims collected.")

    lines.extend(["", "## Sources"])
    for src in sources:
        lines.append(f"- [{src.get('source_id', '')}] {src.get('title', 'Untitled')}")

    return {
        "final_answer": "\n".join(lines),
        "completion_status": "completed",
    }


# ---------------------------------------------------------------------------
# Node factory bound to Workflow
# ---------------------------------------------------------------------------

def build_nodes(handlers: AgentHandlers | None = None) -> dict[str, AgentHandler]:
    """Construct the mapping of LangGraph node names to node callables."""
    h = handlers or AgentHandlers()

    qu_fn = _resolve_handler(
        h.query_understanding, "src.agents.query_understanding", _default_query_understanding
    )
    rp_fn = _resolve_handler(
        h.research_planner, "src.agents.research_planner", _default_research_planner
    )
    sup_fn = _resolve_handler(
        h.supervisor, "src.agents.supervisor", _default_supervisor
    )
    rag_fn = _resolve_handler(
        h.knowledge,
        "src.agents.knowledge_agent",
        _default_specialist("knowledge", "rag_evidence"),
    )
    web_fn = _resolve_handler(
        h.web,
        "src.agents.web_research_agent",
        _default_specialist("web", "web_evidence"),
    )
    acad_fn = _resolve_handler(
        h.academic,
        "src.agents.academic_agent",
        _default_specialist("academic", "academic_evidence"),
    )
    data_fn = _resolve_handler(
        h.data_analysis,
        "src.agents.data_analysis_agent",
        _default_specialist("data_analysis", "data_analysis_results"),
    )
    verif_fn = _resolve_handler(
        h.verification, "src.agents.verification_agent", _default_verification
    )
    critic_fn = _resolve_handler(
        h.critic, "src.agents.critic_agent", _default_critic
    )
    report_fn = _resolve_handler(
        h.report, "src.agents.report_agent", _default_report
    )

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
        "query_understanding": lambda s: _safe_execute("query_understanding", qu_fn, s),
        "clarification_gate": clarification_gate_node,
        "research_planner": lambda s: _safe_execute("research_planner", rp_fn, s),
        "supervisor": lambda s: _safe_execute("supervisor", sup_fn, s),
        "knowledge_agent": lambda s: _safe_execute("knowledge", rag_fn, s),
        "web_research_agent": lambda s: _safe_execute("web", web_fn, s),
        "academic_agent": lambda s: _safe_execute("academic", acad_fn, s),
        "data_analysis_agent": lambda s: _safe_execute("data_analysis", data_fn, s),
        "evidence_collector": evidence_collector_node,
        "verification_agent": lambda s: _safe_execute("verification", verif_fn, s),
        "critic_agent": lambda s: _safe_execute("critic", critic_fn, s),
        "report_agent": lambda s: _safe_execute("report", report_fn, s),
    }
