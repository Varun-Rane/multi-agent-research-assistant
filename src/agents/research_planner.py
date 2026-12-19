"""Agent 2: Research Planning Agent."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.graph.state import ResearchState
from src.llm.model import LLMProviderError, get_llm_with_fallback
from src.llm.prompts import build_agent_prompt
from src.tools.document_tools import ALLOWED_DATA_EXTENSIONS, ALLOWED_DOCUMENT_EXTENSIONS
from src.utils.logging_config import get_logger

logger = get_logger("agents.research_planner")

AgentTarget = Literal["knowledge", "web", "academic", "data_analysis"]


class PlannedSubtask(BaseModel):
    """Single executable subtask inside a structured research plan."""

    task_id: str
    description: str
    agent: AgentTarget
    dependencies: list[str] = Field(default_factory=list)
    can_run_parallel: bool = True
    expected_output: str = "Structured findings with source metadata."
    status: str = "pending"


class ResearchPlanSchema(BaseModel):
    """Structured multi-agent execution plan."""

    subtasks: list[PlannedSubtask] = Field(default_factory=list)


def _classify_uploads(uploaded_docs: list[dict[str, Any]]) -> tuple[bool, bool]:
    has_docs = False
    has_tables = False
    for item in uploaded_docs:
        ext = "." + str(item.get("file_type", "")).lower().lstrip(".")
        name = str(item.get("file_name") or item.get("file_path") or "").lower()
        if ext in ALLOWED_DOCUMENT_EXTENSIONS or any(
            name.endswith(e) for e in ALLOWED_DOCUMENT_EXTENSIONS
        ):
            has_docs = True
        if ext in ALLOWED_DATA_EXTENSIONS or any(
            name.endswith(e) for e in ALLOWED_DATA_EXTENSIONS
        ):
            has_tables = True
    return has_docs, has_tables


def _deterministic_plan(state: ResearchState) -> list[dict[str, Any]]:
    query = state.get("user_query", "").strip()
    structured = state.get("structured_query") or {}
    intent = structured.get("intent", "exploratory_survey")
    critic_feedback = state.get("critic_feedback") or {}
    iteration = int(state.get("research_iteration", 0))

    has_docs, has_tables = _classify_uploads(state.get("uploaded_documents") or [])
    focus_suffix = ""
    if critic_feedback and iteration > 0:
        gaps = critic_feedback.get("gaps") or []
        if gaps:
            focus_suffix = f" (Addressing gaps: {'; '.join(str(g) for g in gaps[:2])})"

    subtasks: list[PlannedSubtask] = []

    if has_docs:
        subtasks.append(
            PlannedSubtask(
                task_id=f"knowledge_iter{iteration}",
                description=(
                    f"Retrieve grounded passages from uploaded documents for: "
                    f"{query}{focus_suffix}"
                ),
                agent="knowledge",
                expected_output="Document excerpts with exact filenames and page numbers.",
            )
        )

    if has_tables:
        subtasks.append(
            PlannedSubtask(
                task_id=f"data_iter{iteration}",
                description=(
                    f"Compute summary statistics and comparisons from datasets for: {query}"
                ),
                agent="data_analysis",
                expected_output="Verified numeric summary tables and correlation trends.",
            )
        )

    subtasks.append(
        PlannedSubtask(
            task_id=f"web_iter{iteration}",
            description=f"{query}{focus_suffix}".strip(),
            agent="web",
            expected_output="Credible web evidence with URLs and retrieval dates.",
        )
    )

    if intent in {"literature_review", "comparison", "exploratory_survey", "factual_verification"}:
        subtasks.append(
            PlannedSubtask(
                task_id=f"academic_iter{iteration}",
                description=f"{query}{focus_suffix}".strip(),
                agent="academic",
                expected_output="Peer-reviewed / arXiv abstracts, methodologies, and links.",
            )
        )

    return [t.model_dump() for t in subtasks]


def run(state: ResearchState, *, llm: Any = None) -> dict[str, Any]:
    """Generate or refine the structured multi-agent research plan."""
    uploaded_docs = state.get("uploaded_documents") or []
    has_docs, has_tables = _classify_uploads(uploaded_docs)

    active_llm = llm
    if active_llm is None:
        try:
            active_llm = get_llm_with_fallback(tier="fast", temperature=0.1)
        except LLMProviderError as exc:
            logger.info("LLM unavailable for Research Planner (%s); using deterministic plan.", exc)

    tasks: list[dict[str, Any]] | None = None
    if active_llm is not None:
        try:
            prompt = build_agent_prompt(
                "research_planner",
                "Structured Query: {structured_query}\n"
                "Has Text/PDF Documents: {has_docs}\n"
                "Has Tabular Datasets (CSV/Excel): {has_tables}\n"
                "Prior Critic Feedback: {critic_feedback}\n"
                "Unsupported Claims: {unsupported_claims}",
            )
            structured_runner = active_llm.with_structured_output(ResearchPlanSchema)
            plan = (prompt | structured_runner).invoke(
                {
                    "structured_query": state.get("structured_query") or {},
                    "has_docs": has_docs,
                    "has_tables": has_tables,
                    "critic_feedback": state.get("critic_feedback") or {},
                    "unsupported_claims": state.get("unsupported_claims") or [],
                }
            )
            filtered = [
                t.model_dump()
                for t in plan.subtasks
                if (t.agent != "knowledge" or has_docs)
                and (t.agent != "data_analysis" or has_tables)
            ]
            if filtered:
                tasks = filtered
        except Exception as exc:
            logger.warning("LLM planning failed (%s); falling back to deterministic plan.", exc)

    if not tasks:
        tasks = _deterministic_plan(state)

    return {
        "research_plan": tasks,
        "selected_agents": list(dict.fromkeys(t["agent"] for t in tasks)),
        "completion_status": "planning",
    }
