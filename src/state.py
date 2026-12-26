"""Shared LangGraph ResearchState schema, reducers, and state constructors."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.types import Overwrite

EVIDENCE_FIELDS = ("rag_evidence", "web_evidence", "academic_evidence", "data_analysis_results")
SpecialistAgent = Literal["knowledge", "web", "academic", "data_analysis"]
CompletionStatus = Literal[
    "pending",
    "awaiting_clarification",
    "planning",
    "researching",
    "verifying",
    "reviewing",
    "synthesizing",
    "completed",
    "degraded",
    "failed",
]


def merge_sources(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep the first copy of each source, in research order."""
    merged = []
    seen = set()
    for source in existing + incoming:
        key = _source_dedup_key(source)
        if key and key in seen:
            continue
        merged.append(source)
        seen.add(key)
    return merged


def _source_dedup_key(source: dict[str, Any]) -> str:
    source_id = str(source.get("source_id", "")).strip()
    if source_id:
        return f"id:{source_id}"
    uri = str(source.get("url") or source.get("uri") or source.get("file_path") or "").strip()
    if uri:
        page = source.get("page", "")
        return f"uri:{uri}#p{page}"
    title = str(source.get("title", "")).strip()
    return f"title:{title}" if title else ""


def merge_evidence(previous: list[dict], incoming: list[dict]) -> list[dict]:
    """Ignore repeated hits even when a provider changes rank or retrieval time."""
    seen = set()
    result = []
    for item in previous + incoming:
        text = (
            item.get("content") or item.get("excerpt") or item.get("abstract") or item.get("text")
        )
        key = (item.get("source_id"), " ".join(str(text or "").split()))
        if key[0] and key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


class ResearchState(TypedDict, total=False):
    """Typed shared state passed across all nodes in the LangGraph workflow."""

    # Input & Query Analysis
    user_query: str
    structured_query: dict[str, Any]
    conversation_history: list[dict[str, str]]
    uploaded_documents: list[dict[str, Any]]

    # Clarification / HITL
    needs_clarification: bool
    clarification_questions: list[str]
    requires_human_approval: bool
    human_approved: bool

    # Planning & Routing
    research_plan: list[dict[str, Any]]
    current_route: str
    selected_agents: list[str]
    allowed_agents: list[str] | None
    research_mode: str | None

    # Parallel Accumulated Evidence
    rag_evidence: Annotated[list[dict[str, Any]], merge_evidence]
    web_evidence: Annotated[list[dict[str, Any]], merge_evidence]
    academic_evidence: Annotated[list[dict[str, Any]], merge_evidence]
    data_analysis_results: Annotated[list[dict[str, Any]], merge_evidence]
    agent_execution_results: Annotated[list[dict[str, Any]], operator.add]
    sources: Annotated[list[dict[str, Any]], merge_sources]

    # Verification & Review
    verified_claims: list[dict[str, Any]]
    unsupported_claims: list[dict[str, Any]]
    contradictions: list[dict[str, Any]]
    critic_feedback: dict[str, Any]
    comparison_notes: list[str]
    comparison_gap: str
    verification_gap: str
    objective_status: list[dict[str, Any]]

    # Synthesis & Output
    answer: str
    final_answer: str
    report_artifacts: dict[str, str]

    # Control, Bounds, Errors
    research_iteration: int
    max_iterations: int
    evidence_count: int
    stop_reason: str
    errors: Annotated[list[dict[str, Any]], operator.add]
    completion_status: CompletionStatus


def create_initial_state(
    user_query: str,
    *,
    uploaded_documents: list[dict[str, Any]] | None = None,
    conversation_history: list[dict[str, str]] | None = None,
    max_iterations: int = 3,
    allowed_agents: list[str] | None = None,
    requires_human_approval: bool = False,
) -> ResearchState:
    """Set the starting values for one research question."""
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")

    return ResearchState(
        user_query=user_query.strip(),
        structured_query={},
        conversation_history=list(conversation_history or []),
        uploaded_documents=list(uploaded_documents or []),
        needs_clarification=False,
        clarification_questions=[],
        requires_human_approval=requires_human_approval,
        human_approved=False,
        research_plan=[],
        current_route="start",
        selected_agents=[],
        allowed_agents=allowed_agents,
        research_mode=None,
        rag_evidence=[],
        web_evidence=[],
        academic_evidence=[],
        data_analysis_results=[],
        agent_execution_results=[],
        sources=[],
        verified_claims=[],
        unsupported_claims=[],
        contradictions=[],
        critic_feedback={},
        comparison_notes=[],
        comparison_gap="",
        verification_gap="",
        objective_status=[],
        answer="",
        final_answer="",
        report_artifacts={},
        research_iteration=0,
        max_iterations=max_iterations,
        evidence_count=0,
        stop_reason="",
        errors=[],
        completion_status="pending",
    )


def start_research(state: ResearchState) -> dict[str, Any]:
    """Clear run-local channels once per new input, never on resume or refinement."""
    fresh = create_initial_state(
        state["user_query"],
        uploaded_documents=state.get("uploaded_documents"),
        conversation_history=state.get("conversation_history"),
        allowed_agents=state.get("allowed_agents"),
        max_iterations=state.get("max_iterations", 3),
        requires_human_approval=state.get("requires_human_approval", False),
    )
    # Empty lists alone would append nothing to the previous checkpoint.
    reset = (*EVIDENCE_FIELDS, "agent_execution_results", "sources", "errors")
    return {
        **fresh,
        "research_mode": state.get("research_mode"),
        **{field: Overwrite([]) for field in reset},
    }
