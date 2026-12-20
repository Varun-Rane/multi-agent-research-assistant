"""Turn a question into a plan, then choose the specialists that can run."""

import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.llm import invoke_agent_llm
from src.state import ResearchState, SpecialistAgent
from src.tools.document_tools import ALLOWED_DATA_EXTENSIONS, ALLOWED_DOCUMENT_EXTENSIONS

IntentType = Literal[
    "exploratory_survey",
    "comparison",
    "factual_verification",
    "literature_review",
    "data_analysis",
]


class StructuredQuerySchema(BaseModel):
    """Structured representation of a user research query."""

    intent: IntentType = "exploratory_survey"
    domain: str = "general"
    entities: list[str] = Field(default_factory=list)
    time_constraints: str = ""
    requirements: list[str] = Field(default_factory=list)
    research_scope: str = ""
    needs_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list)


def parse_without_model(query: str, uploaded_docs: list[dict[str, Any]]) -> StructuredQuerySchema:
    """Deterministic fallback parser used when no LLM provider is configured."""
    lower = query.lower()

    if len(query) < 5 or len(query.split()) < 2:
        return StructuredQuerySchema(
            intent="exploratory_survey",
            domain="unspecified",
            research_scope=query,
            needs_clarification=True,
            clarification_questions=[
                "Could you specify the exact topic, scope, or comparison criteria?",
                "Are there specific time periods, datasets, or documents to focus on?",
            ],
        )

    intent: IntentType = "exploratory_survey"
    if any(kw in lower for kw in ("compare", "versus", " vs ", "difference between")):
        intent = "comparison"
    elif any(kw in lower for kw in ("paper", "literature", "study", "arxiv", "research on")):
        intent = "literature_review"
    elif any(kw in lower for kw in ("verify", "true that", "fact check", "is it accurate")):
        intent = "factual_verification"
    elif any(
        str(d.get("file_type", "")).lower() in {"csv", "xlsx", "xls"} for d in uploaded_docs
    ) and any(kw in lower for kw in ("csv", "dataset", "trend", "correlation", "average", "data")):
        intent = "data_analysis"

    years = re.findall(r"\b(?:19|20)\d{2}\b", query)
    time_constraints = f"Years referenced: {', '.join(years)}" if years else ""

    return StructuredQuerySchema(
        intent=intent,
        time_constraints=time_constraints,
        requirements=["Provide grounded findings with explicit citations."],
        research_scope=query,
    )


def understand_query(state: ResearchState, *, llm: Any = None) -> ResearchState:
    """Analyze the raw user query into structured intent, scope, and clarifications."""
    query = state.get("user_query", "").strip()
    uploaded_docs = state.get("uploaded_documents") or []
    history = state.get("conversation_history") or []

    parsed = None
    event = {"agent": "query_understanding", "status": "completed"}
    if len(query) >= 3:
        parsed, event = invoke_agent_llm(
            "query_understanding",
            "User Query: {query}\nUploaded Documents: {docs}\nRecent Conversation Turns: {history}",
            {
                "query": query,
                "docs": [d.get("file_name", "unknown") for d in uploaded_docs],
                "history": history[-4:],
            },
            tier="fast",
            temperature=0.0,
            schema=StructuredQuerySchema,
            fallback="Used rule-based query parsing.",
            llm=llm,
        )

    if parsed is None:
        parsed = parse_without_model(query, uploaded_docs)

    structured_dict = parsed.model_dump()
    structured_dict["raw_query"] = query

    return {
        "agent_execution_results": [event],
        "structured_query": structured_dict,
        "needs_clarification": parsed.needs_clarification,
        "clarification_questions": parsed.clarification_questions,
        "completion_status": "awaiting_clarification" if parsed.needs_clarification else "planning",
    }


class PlannedSubtask(BaseModel):
    """Single executable subtask inside a structured research plan."""

    task_id: str
    description: str
    agent: SpecialistAgent
    dependencies: list[str] = Field(default_factory=list)
    can_run_parallel: bool = True
    expected_output: str = "Structured findings with source metadata."
    status: str = "pending"


class ResearchPlanSchema(BaseModel):
    """Structured multi-agent execution plan."""

    subtasks: list[PlannedSubtask] = Field(default_factory=list)


def upload_types(state: ResearchState) -> set[str]:
    extensions = set()
    for upload in state.get("uploaded_documents", []):
        name = upload.get("file_name") or upload.get("file_path") or ""
        extensions.add(Path(name).suffix.lower())
        if upload.get("file_type"):
            extensions.add("." + upload["file_type"].lower().lstrip("."))
    return extensions


def plan_without_model(state: ResearchState, has_docs: bool, has_tables: bool) -> list[dict]:
    """Give each available specialist one task with the original question."""
    query = state["user_query"]
    iteration = state.get("research_iteration", 0)
    gaps = state.get("critic_feedback", {}).get("gaps", [])
    if iteration and gaps:
        query += f" (Addressing gaps: {'; '.join(gaps[:2])})"

    agents: list[SpecialistAgent] = []
    if has_docs:
        agents.append("knowledge")
    if has_tables:
        agents.append("data_analysis")
    agents.append("web")
    if state.get("structured_query", {}).get("intent") != "data_analysis":
        agents.append("academic")

    tasks = []
    for name in agents:
        task = PlannedSubtask(task_id=f"{name}_iter{iteration}", description=query, agent=name)
        tasks.append(task.model_dump())
    return tasks


def make_plan(state: ResearchState, *, llm=None) -> ResearchState:
    extensions = upload_types(state)
    has_docs = bool(extensions & ALLOWED_DOCUMENT_EXTENSIONS)
    has_tables = bool(extensions & ALLOWED_DATA_EXTENSIONS)

    plan, event = invoke_agent_llm(
        "research_planner",
        "Structured Query: {structured_query}\n"
        "Has Text/PDF Documents: {has_docs}\n"
        "Has Tabular Datasets (CSV/Excel): {has_tables}\n"
        "Prior Critic Feedback: {critic_feedback}\n"
        "Unsupported Claims: {unsupported_claims}",
        {
            "structured_query": state.get("structured_query") or {},
            "has_docs": has_docs,
            "has_tables": has_tables,
            "critic_feedback": state.get("critic_feedback") or {},
            "unsupported_claims": state.get("unsupported_claims") or [],
        },
        tier="fast",
        temperature=0.1,
        schema=ResearchPlanSchema,
        fallback="Used the rule-based research plan.",
        llm=llm,
    )
    tasks = []
    if plan:
        for task in plan.subtasks:
            if task.agent == "knowledge" and not has_docs:
                continue
            if task.agent == "data_analysis" and not has_tables:
                continue
            tasks.append(task.model_dump())
    if not tasks:
        if plan is not None:
            event.update(status="degraded", reason="No usable tasks. Used the rule-based plan.")
        tasks = plan_without_model(state, has_docs, has_tables)

    return {
        "agent_execution_results": [event],
        "research_plan": tasks,
        "completion_status": "planning",
    }


def supervise(state: ResearchState) -> ResearchState:
    """Pick each ready specialist once, respecting the user's source selection."""
    tasks = state.get("research_plan", [])
    allowed = state.get("allowed_agents")
    completed = {task["task_id"] for task in tasks if task.get("status") == "completed"}
    limit = int(os.getenv("MAX_PARALLEL_TASKS", "4"))
    selected = []
    for task in tasks:
        name = task.get("agent")
        if not name or name in selected or task.get("status") == "completed":
            continue
        if allowed is not None and name not in allowed:
            continue
        if any(dep not in completed for dep in task.get("dependencies") or []):
            continue
        selected.append(name)
        if len(selected) >= limit:
            break

    return {
        "selected_agents": selected,
        "current_route": "dispatch" if selected else "evidence_collector",
        "completion_status": "researching",
    }
