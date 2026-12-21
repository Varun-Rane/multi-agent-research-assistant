"""Turn a question into a plan, then choose the specialists that can run."""

import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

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


DATA_TERMS = set(
    "csv dataset trend correlation average mean median data max min maximum minimum "
    "rows columns std missing count".split()
)
PAPER_TERMS = ("paper", "published", "literature", "studies")


def upload_types(uploads: list[dict]) -> set[str]:
    """Read extensions from saved files and from upload metadata."""
    extensions = set()
    for upload in uploads:
        name = upload.get("file_name") or upload.get("file_path") or ""
        extensions.add(Path(name).suffix.lower())
        if upload.get("file_type"):
            extensions.add("." + upload["file_type"].lower().lstrip("."))
    return extensions


def available_agents(state: ResearchState) -> list[SpecialistAgent]:
    """Apply the same attachment and source rules to the initial plan and follow-ups."""
    files = upload_types(state.get("uploaded_documents", []))
    agents: list[SpecialistAgent] = []
    if files & ALLOWED_DOCUMENT_EXTENSIONS:
        agents.append("knowledge")
    if files & ALLOWED_DATA_EXTENSIONS:
        agents.append("data_analysis")
    agents.extend(["web", "academic"])
    allowed = state.get("allowed_agents")
    return [agent for agent in agents if allowed is None or agent in allowed]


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
    elif upload_types(uploaded_docs) & ALLOWED_DATA_EXTENSIONS:
        words = set(re.findall(r"\w+", lower))
        if words & DATA_TERMS or "standard deviation" in lower:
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

    return {
        "agent_execution_results": [event],
        "structured_query": {**parsed.model_dump(), "raw_query": query},
        "needs_clarification": parsed.needs_clarification,
        "clarification_questions": parsed.clarification_questions,
        "completion_status": "awaiting_clarification" if parsed.needs_clarification else "planning",
    }


class PlannedSubtask(BaseModel):
    """Single executable subtask inside a structured research plan."""

    task_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    agent: SpecialistAgent
    dependencies: list[str] = Field(default_factory=list)
    can_run_parallel: bool = True


def task_key(agent: str, description: str) -> tuple[str, str]:
    """The same question can legitimately be sent to different research tools."""
    query = " ".join(description.casefold().split()).rstrip(" ?!.,")
    return agent, "" if agent == "data_analysis" else query


class ResearchPlanSchema(BaseModel):
    """Structured multi-agent execution plan."""

    subtasks: list[PlannedSubtask] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def unique_tasks(self):
        ids = {task.task_id for task in self.subtasks}
        jobs = {task_key(task.agent, task.description) for task in self.subtasks}
        if len(ids) != len(self.subtasks) or len(jobs) != len(self.subtasks):
            raise ValueError("Every task must have a distinct ID and purpose.")
        return self


def benchmark_comparison(state: ResearchState) -> bool:
    """Recognize requests to compare uploaded benchmarks with published work."""
    query = state["user_query"].lower()
    return (
        "benchmark" in query
        and any(word in query for word in ("uploaded", "dataset", "my ", "our "))
        and any(word in query for word in PAPER_TERMS)
    )


def plan_without_model(state: ResearchState, agents: list[SpecialistAgent]) -> list[PlannedSubtask]:
    """Use the original question once per available source."""
    query = state["user_query"]
    topic = query.lower()
    data_only = (
        "data_analysis" in agents
        and state.get("structured_query", {}).get("intent") == "data_analysis"
    )
    if data_only and not any(word in topic for word in PAPER_TERMS):
        agents = [a for a in agents if a != "academic" and (a != "web" or "web" in topic)]

    return [
        PlannedSubtask(task_id=f"{name}_iter0", description=query, agent=name) for name in agents
    ]


def make_plan(state: ResearchState, *, llm=None) -> ResearchState:
    agents = available_agents(state)
    if not agents:
        return {
            "research_plan": [],
            "completion_status": "planning",
            "stop_reason": "No eligible attachments. Add a document or dataset to continue.",
        }

    plan, event = invoke_agent_llm(
        "research_planner",
        "Structured Query: {query}\nAvailable specialists: {agents}\nPlan the initial round only.",
        {
            "query": state.get("structured_query") or {"raw_query": state["user_query"]},
            "agents": agents,
        },
        tier="fast",
        temperature=0.1,
        schema=ResearchPlanSchema,
        fallback="Used the rule-based research plan.",
        llm=llm,
    )
    tasks = [task for task in plan.subtasks if task.agent in agents] if plan else []

    # Benchmark comparisons need both sides whenever the user allows both.
    required = {"data_analysis", "academic"}
    missing_side = (
        benchmark_comparison(state)
        and required.issubset(agents)
        and not required.issubset(task.agent for task in tasks)
    )
    if not tasks or missing_side:
        if plan is not None:
            event.update(status="degraded", reason="Incomplete plan. Used the rule-based plan.")
        tasks = plan_without_model(state, agents)

    return {
        "agent_execution_results": [event],
        "research_plan": [{**task.model_dump(), "status": "pending"} for task in tasks],
        "completion_status": "planning",
    }


def supervise(state: ResearchState) -> ResearchState:
    """Schedule one batch. Independent agents can run together, serial tasks run alone."""
    tasks = [dict(task) for task in state.get("research_plan", [])]
    allowed = state.get("allowed_agents")
    completed = {t["task_id"] for t in tasks if t.get("status") == "completed"}
    limit = max(1, int(os.getenv("MAX_PARALLEL_TASKS", "4")))
    selected = []
    for task in tasks:
        if task.get("status", "pending") != "pending":
            continue
        name = task.get("agent")
        if allowed is not None and name not in allowed:
            task.update(status="skipped", reason="Excluded by source settings.")
            continue
        if not name or name in selected or not completed.issuperset(task.get("dependencies") or []):
            continue
        serial = not task.get("can_run_parallel", True)
        if selected and serial:
            break
        task["status"] = "running"
        selected.append(name)
        if serial or len(selected) >= limit:
            break

    events = []
    if not selected:
        # A failed, missing or circular prerequisite must never cause a busy loop.
        for task in tasks:
            if task.get("status", "pending") == "pending":
                reason = "Blocked by an unresolved dependency."
                task.update(status="failed", reason=reason)
                events.append(
                    {
                        "agent": task.get("agent", "supervisor"),
                        "task_id": task.get("task_id"),
                        "status": "failed",
                        "reason": reason,
                    }
                )

    return {
        "research_plan": tasks,
        "selected_agents": selected,
        "agent_execution_results": events,
        "current_route": "dispatch" if selected else "evidence_collector",
        "completion_status": "researching",
    }
