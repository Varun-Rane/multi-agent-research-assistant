"""Turn a question into a plan, then choose the specialists that can run."""

import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from src.agents.scope import research_scope, scoped_agents
from src.llm import invoke_agent_llm
from src.state import ResearchState, SpecialistAgent
from src.tools.dataset_queries import dataset_request, local_statistic
from src.tools.document_tools import (
    ALLOWED_DATA_EXTENSIONS,
    ALLOWED_DOCUMENT_EXTENSIONS,
    asks_for_methods,
    document_comparison,
)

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
    scoped = state.get("structured_query", {}).get("specialists", agents)
    return [agent for agent in agents if agent in scoped and (allowed is None or agent in allowed)]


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


def article_topic(query: str) -> str:
    """Separate a writing instruction from the subject sent to search providers."""
    request = re.fullmatch(
        r"(?:please )?(?:write|prepare|draft|create|generate|give me|produce) "
        r"(?:(?:a|an|the|brief|concise|short|detailed|comprehensive|"
        r"research|in-depth|long|quick) )*"
        r"(?:blog(?: post| report| article)?|article|report)"
        r"(?: (?:on|about|covering) |:\s*)(?:the (?:topic|subject) of )?(.+)",
        " ".join(query.split()),
        re.I,
    )
    if not request:
        return ""
    subject = re.sub(r"\s+with (?:sources|references|citations)\.?$", "", request[1], flags=re.I)
    # Keep a requested time range in the brief, outside the topic we match in sources.
    subject = re.split(
        r"(?:\s+from\s+|\s+covering\s+|,\s*)(?:its |the )?"
        r"(?:history|origins?|inception|beginnings?|milestones?)\b",
        subject,
        maxsplit=1,
        flags=re.I,
    )[0]
    subject = re.sub(r"^(?:the )?history of ", "", subject, flags=re.I)
    return subject.strip(' ,."“”?!')


def limitation_subject(query: str, history: list[dict]) -> str:
    """Resolve a short follow-up from the previous user topic, never from an answer."""
    if not re.fullmatch(
        r"(?:please )?(?:explain|describe|what are|discuss) (?:its|their|the) "
        r"(?:limitations|drawbacks|disadvantages)(?: in (?:more )?detail)?[?.!]*",
        query,
        re.I,
    ):
        return ""
    previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    if re.search(r"\b(?:uploaded|attached|my|file|dataset|pdf|csv)\b", previous, re.I):
        return ""
    topic = re.sub(
        r"^(?:conduct a literature review of|explain|research|tell me about|what is) ",
        "",
        previous,
        flags=re.I,
    ).strip(" .?!")
    # Do not forward a previous message, pasted block or URL as a new search topic.
    if len(topic.split()) > 12 or not re.fullmatch(r"[\w +\-]+", topic):
        return ""
    return topic


def understand_query(state: ResearchState, *, llm: Any = None) -> ResearchState:
    """Analyze the raw user query into structured intent, scope, and clarifications."""
    query = state.get("user_query", "").strip()
    uploaded_docs = state.get("uploaded_documents") or []
    history = state.get("conversation_history") or []
    subject = limitation_subject(query, history)
    resolved = f"Limitations of {subject}" if subject else query

    parsed = None
    event = {"agent": "query_understanding", "status": "completed"}
    agents = available_agents(state)
    brief = research_scope(resolved, agents)
    if subject:
        brief["contract"] = "deep"
    agents = scoped_agents(resolved, agents, brief)
    brief["specialists"] = agents
    if brief["criteria"]:
        brief["documents"] = list(
            dict.fromkeys(
                str(Path(d["file_path"]))
                for d in uploaded_docs
                if d.get("file_path")
                and Path(d["file_path"]).suffix.lower() in ALLOWED_DOCUMENT_EXTENSIONS
            )
        )
    if brief["alternatives"]:
        brief["entities"] = brief["alternatives"]
    local = "data_analysis" in agents and local_statistic(query, history)
    documents = agents == ["knowledge"] and document_comparison(query)
    methods = agents == ["knowledge"] and asks_for_methods(query)
    topic = article_topic(query) if "data_analysis" not in agents and not documents else ""
    if topic:
        parsed = StructuredQuerySchema(intent="exploratory_survey", research_scope=topic)
    elif (
        brief["contract"] == "combined"
        and {"data_analysis", "knowledge"} <= set(agents)
        and re.search(r"\bcompare\b", query, re.I)
        and re.search(r"\b(study|document|paper|file)\b", query, re.I)
        and not re.search(
            r"\b(accuracy|latency|recall|metric|precision|mean|rate|benchmark)\b", query, re.I
        )
    ):
        parsed = StructuredQuerySchema(
            intent="comparison",
            research_scope=query,
            needs_clarification=True,
            clarification_questions=[
                "Which shared measurement and units connect the dataset to the study?"
            ],
        )
        brief["requires_link"] = True
    elif re.fullmatch(r"research\s+\w{1,3}[.?]?", query, re.I):
        parsed = StructuredQuerySchema(
            needs_clarification=True,
            clarification_questions=[
                "Which application, audience or research question should the overview focus on?"
            ],
        )
        brief["contract"] = "overview"
    elif local:
        parsed = StructuredQuerySchema(intent="data_analysis", research_scope=query)
    elif (documents or methods) and not state.get("requires_human_approval"):
        parsed = StructuredQuerySchema(
            intent="comparison" if documents else "exploratory_survey", research_scope=query
        )
    elif (
        brief["contract"] in {"dataset", "document", "literature", "current", "technical", "deep"}
        or brief["alternatives"]
        or (brief["contract"] == "overview" and not state.get("requires_human_approval"))
    ):
        parsed = parse_without_model(resolved, uploaded_docs)
        parsed.needs_clarification = False
        parsed.clarification_questions = []
    elif len(query) >= 3:
        parsed, event = invoke_agent_llm(
            "query_understanding",
            "User Query: {query}\nUploaded Documents: {docs}\nRecent Conversation Turns: {history}",
            {
                "query": resolved,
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
        parsed = parse_without_model(resolved, uploaded_docs)

    return {
        "agent_execution_results": [event],
        "structured_query": {
            **parsed.model_dump(),
            **brief,
            "requirements":list(dict.fromkeys([*brief["objectives"], *parsed.requirements])),
            "raw_query": query,
            "resolved_query": resolved,
            "limitation_subject": subject,
            "local_methods": methods,
            "local_statistic": local,
            "local_comparison": documents,
            "article_topic": topic,
            "brief": bool(topic and re.search(r"\b(brief|concise|short|quick)\b", query, re.I)),
            "timeline": bool(
                topic
                and re.search(
                    r"\b(history|origins?|inception|beginnings?|milestones?)\b", query, re.I
                )
                and re.search(r"\b(current|latest|today|now|present|recent)\b", query, re.I)
            ),
        },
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


def document_question(state: ResearchState) -> str:
    """Resolve the subject of a short follow-up using only previous user questions."""
    query = state["user_query"]
    history = state.get("conversation_history", [])
    if history and query.lower().startswith(("what about ", "how about ", "what is ", "and ")):
        measure, kind, selector = dataset_request(query, history)
        if kind == "filter":
            return f"{measure} for {selector}"
        if not kind:
            return measure
    return query


def benchmark_comparison(state: ResearchState) -> bool:
    """Recognize requests to compare uploaded benchmarks with published work."""
    query = state["user_query"].lower()
    return (
        "benchmark" in query
        and any(word in query for word in ("uploaded", "dataset", "csv", "my ", "our "))
        and any(word in query for word in PAPER_TERMS)
    )


def plan_without_model(state: ResearchState, agents: list[SpecialistAgent]) -> list[PlannedSubtask]:
    """Use the resolved question once per available source."""
    query = state.get("structured_query", {}).get("resolved_query") or state["user_query"]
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

    query = state.get("structured_query", {})
    if query.get("requires_link") and not state.get("human_approved"):
        return {"research_plan": [], "stop_reason": state["clarification_questions"][0]}
    if topic := query.get("article_topic"):
        # Only web search needs the extra historical keywords. Papers and local files
        # are searched for the subject itself.
        web_query = f"{topic} history milestones" if query.get("timeline") else topic
        return {
            "agent_execution_results": [{"agent": "research_planner", "status": "completed"}],
            "research_plan": [
                {
                    **PlannedSubtask(
                        task_id=f"{agent}_iter0",
                        description=web_query if agent == "web" else topic,
                        agent=agent,
                    ).model_dump(),
                    "status": "pending",
                }
                for agent in agents
            ],
            "completion_status": "planning",
        }
    if query.get("local_statistic") or query.get("local_comparison") or query.get("local_methods"):
        specialist: SpecialistAgent = (
            "data_analysis" if query.get("local_statistic") else "knowledge"
        )
        task = PlannedSubtask(
            task_id=f"{specialist}_iter0", description=state["user_query"], agent=specialist
        )
        return {
            "agent_execution_results": [{"agent": "research_planner", "status": "completed"}],
            "research_plan": [
                {
                    **task.model_dump(),
                    "status": "pending",
                    "expected_evidence": query.get("objectives", []),
                }
            ],
            "completion_status": "planning",
        }

    if query.get("contract") and (
        len(agents) == 1 or query["contract"] in {"deep", "literature", "current", "technical"}
    ):
        subject = query["subject"]
        plan = []
        for agent in agents:
            terms = [query["resolved_query"]]
            if agent in {"web", "academic"}:
                suffix = {"web": "official overview", "academic": "methods evaluation limitations"}[
                    agent
                ]
                if query["contract"] == "current":
                    suffix = "official announcement " + str(query["period"] or "")
                if query["contract"] == "technical":
                    suffix = "architecture implementation documentation"
                terms = [f"{subject} {suffix}".strip()]
                if query["alternatives"]:
                    terms = [
                        f"{name} features limitations documentation"
                        for name in query["alternatives"]
                    ]
            for term in dict.fromkeys(terms):
                plan.append(
                    dict(
                        task_id=f"{agent}_{len(plan)}",
                        agent=agent,
                        description=term,
                        status="pending",
                        dependencies=[],
                        can_run_parallel=True,
                        expected_evidence=query["objectives"],
                    )
                )
        return {
            "research_plan": plan,
            "completion_status": "planning",
            "agent_execution_results": [{"agent": "research_planner", "status": "completed"}],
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

    # The planner must include both sides when a comparison is possible.
    required = set()
    if benchmark_comparison(state) and {"data_analysis", "academic"}.issubset(agents):
        required.update({"data_analysis", "academic"})
    if document_comparison(state["user_query"]) and "knowledge" in agents:
        required.add("knowledge")
    missing_side = not required.issubset(task.agent for task in tasks)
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
