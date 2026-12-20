"""Shared LangGraph ResearchState schema, reducers, and state constructors."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.types import Overwrite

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
    """Pure LangGraph reducer that merges source records without duplicates.

    Deduplicates by ``source_id`` when present, falling back to ``uri``/``url``/``title``.
    """
    merged: list[dict[str, Any]] = list(existing or [])
    seen_keys: set[str] = set()

    for item in merged:
        key = _source_dedup_key(item)
        if key:
            seen_keys.add(key)

    for item in incoming or []:
        key = _source_dedup_key(item)
        if key and key in seen_keys:
            continue
        if key:
            seen_keys.add(key)
        merged.append(item)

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

    # Parallel Accumulated Evidence
    rag_evidence: Annotated[list[dict[str, Any]], operator.add]
    web_evidence: Annotated[list[dict[str, Any]], operator.add]
    academic_evidence: Annotated[list[dict[str, Any]], operator.add]
    data_analysis_results: Annotated[list[dict[str, Any]], operator.add]
    agent_execution_results: Annotated[list[dict[str, Any]], operator.add]
    sources: Annotated[list[dict[str, Any]], merge_sources]

    # Verification & Review
    verified_claims: list[dict[str, Any]]
    unsupported_claims: list[dict[str, Any]]
    contradictions: list[dict[str, Any]]
    critic_feedback: dict[str, Any]

    # Synthesis & Output
    final_answer: str
    report_artifacts: dict[str, str]

    # Control, Bounds, Errors
    research_iteration: int
    max_iterations: int
    errors: Annotated[list[dict[str, Any]], operator.add]
    completion_status: CompletionStatus


def create_initial_state(
    user_query: str,
    *,
    uploaded_documents: list[dict[str, Any]] | None = None,
    conversation_history: list[dict[str, str]] | None = None,
    max_iterations: int = 3,
    requires_human_approval: bool = False,
) -> ResearchState:
    """Create a well-formed initial :class:`ResearchState` with safe defaults.

    Args:
        user_query: Raw research request from the user.
        uploaded_documents: Optional list of uploaded file metadata dicts.
        conversation_history: Prior conversation turns to seed memory.
        max_iterations: Maximum verification-critic refinement loops (>= 1).
        requires_human_approval: Whether HITL approval gates are active.

    Returns:
        Initialized ``ResearchState`` ready for ``graph.invoke(...)``.
    """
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
        final_answer="",
        report_artifacts={},
        research_iteration=0,
        max_iterations=max_iterations,
        errors=[],
        completion_status="pending",
    )


def start_research(state: ResearchState) -> dict[str, Any]:
    """Clear run-local channels once per new input, never on resume or refinement."""
    fresh = create_initial_state(
        state["user_query"],
        uploaded_documents=state.get("uploaded_documents"),
        conversation_history=state.get("conversation_history"),
        max_iterations=state.get("max_iterations", 3),
        requires_human_approval=state.get("requires_human_approval", False),
    )
    # Empty lists alone would append nothing to the previous checkpoint.
    return {
        **fresh,
        "rag_evidence": Overwrite([]),
        "web_evidence": Overwrite([]),
        "academic_evidence": Overwrite([]),
        "data_analysis_results": Overwrite([]),
        "agent_execution_results": Overwrite([]),
        "sources": Overwrite([]),
        "errors": Overwrite([]),
    }
