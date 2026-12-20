"""Read build_workflow first. Each agent reads the state and returns only its changes."""

import logging
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from src.agents import planning, specialists
from src.agents.critic import review
from src.agents.report import write_report
from src.agents.verification import verify
from src.state import EVIDENCE_FIELDS, ResearchState, start_research

logger = logging.getLogger(__name__)

SPECIALISTS = {
    "knowledge": "knowledge_agent",
    "web": "web_research_agent",
    "academic": "academic_agent",
    "data_analysis": "data_analysis_agent",
}


def route_after_query_understanding(
    state: ResearchState,
) -> Literal["clarification_gate", "research_planner"]:
    if state.get("needs_clarification") and not state.get("human_approved"):
        return "clarification_gate"
    return "research_planner"


def clarify(state: ResearchState) -> dict:
    """Pause for the user only if they enabled clarification."""
    query = state["user_query"]
    if state.get("requires_human_approval"):
        reply = interrupt(
            {
                "type": "clarification_required",
                "questions": state.get("clarification_questions", []),
                "original_query": query,
            }
        )
        if reply and str(reply).strip():
            query += f"\nClarification: {str(reply).strip()}"
    return {
        "user_query": query,
        "needs_clarification": False,
        "human_approved": True,
        "completion_status": "planning",
    }


def route_from_supervisor(state: ResearchState) -> list[Send] | str:
    """Each Send runs one specialist in parallel on the same question."""
    jobs = []
    for agent in dict.fromkeys(state.get("selected_agents", [])):
        if agent in SPECIALISTS:
            jobs.append(Send(SPECIALISTS[agent], state))
    return jobs or "evidence_collector"


def collect_evidence(state: ResearchState) -> dict:
    """The reducers already combined parallel results. Include any nested citations."""
    sources = []
    for field in EVIDENCE_FIELDS:
        for item in state.get(field, []):
            if isinstance(item.get("source"), dict):
                sources.append(item["source"])
    return {"sources": sources, "completion_status": "verifying"}


def route_after_verification(state: ResearchState) -> Literal["critic_agent", "report_agent"]:
    if state["research_iteration"] >= state["max_iterations"]:
        return "report_agent"
    if state.get("current_route") in {"sufficient", "complete", "report"}:
        return "report_agent"
    if (
        state.get("current_route") == "needs_more_research"
        or not state.get("verified_claims")
        or state.get("unsupported_claims")
        or state.get("contradictions")
    ):
        return "critic_agent"
    return "report_agent"


def failed_step(agent: str, state: ResearchState, exc: Exception) -> dict:
    """Record the error type without copying keys or request details into reports."""
    kind = type(exc).__name__
    logger.error("Node '%s' failed (%s).", agent, kind)
    message = f"The {agent} agent failed ({kind})."
    update: dict[str, Any] = {
        "errors": [{"agent": agent, "error_type": kind, "message": message}],
        "agent_execution_results": [{"agent": agent, "status": "failed", "reason": message}],
    }
    if agent == "research_planner":
        update["research_plan"] = []
    elif agent == "supervisor":
        update["selected_agents"] = []
    elif agent == "verification":
        update.update(verified_claims=[], current_route="report")
    elif agent == "critic":
        # A failing critic must still consume one attempt.
        update["research_iteration"] = int(state.get("research_iteration", 0)) + 1
    elif agent == "report":
        update.update(completion_status="failed", final_answer=message, report_artifacts={})
    return update


def safe_step(name, run):
    """Give every agent the same failure handling, including optional test replacements."""

    def step(state: ResearchState) -> dict:
        try:
            changes = run(state)
            if not isinstance(changes, dict):
                raise TypeError("An agent must return a dictionary.")
            if name == "report" and not str(changes.get("final_answer") or "").strip():
                raise ValueError("Empty report.")
            return changes
        except Exception as exc:
            return failed_step(name, state, exc)

    return step


def build_workflow(*, checkpointer=None, handlers=None):
    """Connect the nodes once. Tests can replace individual agents with local functions."""
    graph = StateGraph[Any](ResearchState)

    def agent(name, action):
        return safe_step(name, (handlers or {}).get(name, action))

    graph.add_node("start_research", start_research)
    graph.add_node("query_understanding", agent("query_understanding", planning.understand_query))
    graph.add_node("clarification_gate", clarify)
    graph.add_node("research_planner", agent("research_planner", planning.make_plan))
    graph.add_node("supervisor", agent("supervisor", planning.supervise))
    graph.add_node("knowledge_agent", agent("knowledge", specialists.search_documents))
    graph.add_node("web_research_agent", agent("web", specialists.search_web))
    graph.add_node("academic_agent", agent("academic", specialists.search_papers))
    graph.add_node("data_analysis_agent", agent("data_analysis", specialists.analyze_data))
    graph.add_node("evidence_collector", collect_evidence)
    graph.add_node("verification_agent", agent("verification", verify))
    graph.add_node("critic_agent", agent("critic", review))
    graph.add_node("report_agent", agent("report", write_report))

    # 1. Understand the question, asking for clarification if needed.
    graph.add_edge(START, "start_research")
    graph.add_edge("start_research", "query_understanding")
    graph.add_conditional_edges("query_understanding", route_after_query_understanding)
    graph.add_edge("clarification_gate", "query_understanding")

    # 2. Plan once per round and collect all selected specialists' results.
    graph.add_edge("research_planner", "supervisor")
    graph.add_conditional_edges(
        "supervisor", route_from_supervisor, [*SPECIALISTS.values(), "evidence_collector"]
    )
    for node in SPECIALISTS.values():
        graph.add_edge(node, "evidence_collector")

    # 3. Verify the evidence, then refine the plan or finish.
    graph.add_edge("evidence_collector", "verification_agent")
    graph.add_conditional_edges("verification_agent", route_after_verification)
    graph.add_edge("critic_agent", "research_planner")
    graph.add_edge("report_agent", END)
    return graph.compile(checkpointer=checkpointer)
