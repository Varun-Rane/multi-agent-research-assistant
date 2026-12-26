"""Review gaps and schedule one focused follow-up in the current investigation."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from pydantic import BaseModel, Field

from src.agents.articles import timeline_periods
from src.agents.planning import PlannedSubtask, available_agents, benchmark_comparison, task_key
from src.agents.response import missing_coverage
from src.agents.specialists import uploaded_paths
from src.llm import invoke_agent_llm
from src.state import ResearchState, SpecialistAgent
from src.tools.document_tools import ALLOWED_DOCUMENT_EXTENSIONS, document_comparison


class CriticReviewSchema(BaseModel):
    requires_additional_research: bool = True
    target_agent: SpecialistAgent | None = None
    recommended_followups: list[str] = Field(default_factory=list)
    missing_perspectives: list[str] = Field(default_factory=list)


def available_targets(state: ResearchState) -> list[SpecialistAgent]:
    """Rank available specialists using the gap and the evidence already cited."""
    plan = state.get("research_plan", [])
    attempted = [task["agent"] for task in plan]
    failed = {task["agent"] for task in plan if task.get("status") == "failed"}
    if state.get("structured_query", {}).get("article_topic") and any(
        e["agent"] == "web"
        and e.get("error_type") in {"TimeoutException", "TimeoutError", "DDGSException"}
        for e in state.get("errors", [])
    ):
        failed.discard("web")
    # A dataset profile covers the whole file, so never schedule it twice.
    targets = [a for a in available_agents(state) if a not in failed]
    if "data_analysis" in attempted:
        targets = [a for a in targets if a != "data_analysis"]

    cited = {sid for c in state.get("verified_claims", []) for sid in c.get("source_ids", [])}
    types = {s.get("type") for s in state.get("sources", []) if s.get("source_id") in cited}
    if state.get("comparison_gap"):
        if document_comparison(state["user_query"]):
            paths = uploaded_paths(state, ALLOWED_DOCUMENT_EXTENSIONS)
            return ["knowledge"] if "knowledge" in targets and len(set(paths)) >= 2 else []
        needed: SpecialistAgent = "academic" if "dataset" in types else "data_analysis"
        return [needed] if needed in targets else []

    intent = state.get("structured_query", {}).get("intent")
    if intent == "data_analysis" and not set(attempted) & {"web", "academic"}:
        return [a for a in targets if a == "data_analysis"]
    preferred = (
        "academic"
        if intent == "literature_review" or state.get("contradictions")
        else "data_analysis"
    )
    kind = {"knowledge": "document", "data_analysis": "dataset"}

    def priority(agent):
        return kind.get(agent, agent) in types, attempted.count(agent), agent != preferred

    return sorted(targets, key=priority)


def focused_query(state: ResearchState, agent: str, gap: str) -> str:
    """Use question words for public searches. Critic text can contain private excerpts."""
    query = state.get("structured_query", {}).get("resolved_query") or state["user_query"]
    if agent == "knowledge":
        return f"{query} {gap}".strip()
    if agent == "data_analysis":
        return query
    if topic := state.get("structured_query", {}).get("article_topic"):
        if state["structured_query"].get("timeline"):
            year = date.today().year
            periods = timeline_periods(c["claim"] for c in state.get("verified_claims", []))
            if "current" not in periods:
                if not state.get("research_iteration"):
                    return f"{topic} {year} press release"
                if not periods:
                    return f"{topic} history origins filetype:pdf"
                return f"{topic} {year} latest developments"
            if "history" not in periods:
                return f"{topic} history origins filetype:pdf"
        if state.get("research_iteration", 0) == 0:
            return f'"{topic}" overview filetype:pdf'
        return f"{topic} history and recent developments"
    brief = state.get("structured_query", {})
    if brief.get("contract") == "overview" and brief.get("objectives"):
        gaps = missing_coverage(brief, state.get("verified_claims", []))
        # Use only our objective vocabulary. Never copy private critic output into search.
        terms = {
            "history": "history origins",
            "organization": "organizational structure",
            "roles": "roles and responsibilities",
            "overview": "definition overview",
            "limitations": "limitations and challenges",
            "benefits": "benefits",
            "applications": "applications",
            "risks": "risks",
            "background": "background",
            "key aspects": "key characteristics",
        }
        previous = {
            task.get("description", "").casefold() for task in state.get("research_plan", [])
        }
        for objective, words in terms.items():
            if objective in gaps:
                search = f"{brief['subject']} {words}"
                if search.casefold() not in previous:
                    return search
    if state.get("verification_gap", "").startswith("Coverage missing for "):
        subject = brief["subject"].strip()
        missing = (
            state["verification_gap"].removeprefix("Coverage missing for ").rstrip(".").strip()
        )
        suffix = "independent analysis" if state.get("research_iteration") else "history overview"
        if not missing or missing.casefold() == subject.casefold():
            # Never duplicate the subject name inside a refinement search query.
            return f"{subject} {suffix}"
        if subject.casefold() in missing.casefold():
            return f"{missing} {suffix}"
        return f"{subject} {missing} {suffix}"
    if brief.get("contract") == "overview" and state.get("research_iteration"):
        return f'"{brief["subject"]}" background key facts'
    words = re.findall(r"[\w.+-]+", query)
    if benchmark_comparison(state):
        # Keep model names and metrics together, e.g. "Mistral 7B latency accuracy".
        skip = set(
            "compare mean and the with from uploaded our my dataset benchmark published in for "
            "studies results papers paper cite sources flag missing conditions units".split()
        )
        terms = [w.strip(".") for w in words if w.strip(".").lower() not in skip]
        if terms:
            return " ".join(list(dict.fromkeys(terms))[:8]) + " benchmark results"
    focus = set(re.findall(r"\w+", gap.lower()))
    keywords = [w for w in words if w.lower() in focus and len(w) > 3]
    topic = " ".join(dict.fromkeys(keywords)) if len(set(keywords)) >= 2 else query
    if state.get("contradictions"):
        return topic + " independent replication results"
    if agent == "academic":
        return topic + " evaluation metrics experimental results"
    return topic + " primary source official documentation"


def assess_gap(state: ResearchState, targets: list[SpecialistAgent], llm):
    """Ask for a specific missing perspective only if a specialist can act on it."""
    issues = [item["claim"] for item in state.get("unsupported_claims", []) if item.get("claim")]
    conflicts = state.get("contradictions", [])
    gap = state.get("comparison_gap") or state.get("verification_gap")
    if not gap and conflicts:
        gap = "Reconcile conflicting evidence about " + conflicts[0].get("topic", "this topic")
    if not gap:
        gap = issues[0] if issues else "Find independent supporting evidence."

    event = {"agent": "critic", "status": "completed"}
    decision = None
    if targets:
        decision, event = invoke_agent_llm(
            "critic",
            "Question: {query}\nGap: {gap}\nEligible specialists: {targets}\n"
            "Previous tasks: {tasks}\nSupported: {verified}\n"
            "Unsupported: {issues}\nContradictions: {conflicts}",
            {
                "query": state["user_query"],
                "gap": gap,
                "targets": targets,
                "tasks": [
                    (t["agent"], t.get("description")) for t in state.get("research_plan", [])
                ],
                "verified": state.get("verified_claims", [])[:8],
                "issues": issues[:5],
                "conflicts": conflicts[:4],
            },
            tier="primary",
            temperature=0.1,
            schema=CriticReviewSchema,
            fallback="Used rule-based critique.",
            llm=llm,
        )

    decision = decision or CriticReviewSchema(requires_additional_research=bool(targets))
    gaps = decision.recommended_followups or decision.missing_perspectives or [gap]
    return decision, gaps, event


def review(state: ResearchState, *, llm: Any = None) -> ResearchState:
    """Finish or add one new task without re-planning settled work."""
    targets: list[SpecialistAgent] = available_targets(state)
    topic = state.get("structured_query", {}).get("article_topic")
    brief = state.get("structured_query", {})
    overview_gap = (
        brief.get("contract") == "overview"
        and state.get("verification_gap")
        and "web" in targets
        and missing_coverage(brief, state.get("verified_claims", []))
    )
    criteria = brief.get("criteria", [])
    missing = [
        r["description"]
        for r in state.get("objective_status", [])
        if r["status"] == "missing" and r["description"] in criteria
    ]
    if criteria:
        targets = ["knowledge"] if missing and "knowledge" in targets else []
        decision = CriticReviewSchema(requires_additional_research=bool(targets))
        gaps = missing or ["No additional document search can resolve the remaining review."]
        event = {"agent": "critic", "status": "completed"}
    elif (topic or overview_gap) and "web" in targets:
        # The first search can yield only unrelated papers. Try a different web query.
        targets = ["web"]
        decision = CriticReviewSchema()
        gaps = [state.get("verification_gap") or "Find additional independent sources."]
        event = {"agent": "critic", "status": "completed"}
    else:
        decision, gaps, event = assess_gap(state, targets, llm)
    if decision.target_agent and decision.target_agent in targets:
        targets = [decision.target_agent]
    elif decision.target_agent:
        event.update(status="degraded", reason="Ignored an unavailable specialist suggestion.")

    plan = list(state.get("research_plan", []))
    previous = {task_key(t["agent"], t.get("description", "")) for t in plan}
    iteration = state.get("research_iteration", 0) + 1
    stop = "No eligible specialist can resolve the remaining gap."
    if targets and not decision.requires_additional_research:
        stop = "The critic found no useful additional research."
    elif targets:
        stop = "All proposed searches have already run."
        for agent in targets:
            query = (
                ("Find evidence for " + ", ".join(missing))
                if missing
                else focused_query(state, agent, gaps[0])
            )
            if task_key(agent, query) in previous:
                continue
            task_id = f"followup_{iteration}_{agent}"
            while any(t.get("task_id") == task_id for t in plan):
                task_id += "_next"
            task = PlannedSubtask(task_id=task_id, agent=agent, description=query)
            plan.append({**task.model_dump(), "status": "pending", "round": iteration})
            if missing:
                plan[-1]["expected_evidence"] = missing
            event["target_agent"] = agent
            stop = ""
            break

    return {
        "research_iteration": iteration,
        "research_plan": plan,
        "stop_reason": stop,
        "critic_feedback": {
            **decision.model_dump(),
            "requires_additional_research": not stop,
            "target_agent": event.get("target_agent"),
            "gaps": gaps,
            "iteration": iteration,
        },
        "completion_status": "reviewing",
        "agent_execution_results": [
            {**event, "iteration": iteration, "followups_count": int(not stop)}
        ],
    }
