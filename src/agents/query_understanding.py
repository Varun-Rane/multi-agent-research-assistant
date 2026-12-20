"""Agent 1: Query Understanding Agent."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.graph.state import ResearchState
from src.llm.model import invoke_agent_llm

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


def _heuristic_understand_query(
    query: str, uploaded_docs: list[dict[str, Any]]
) -> StructuredQuerySchema:
    """Deterministic fallback parser used when no LLM provider is configured."""
    cleaned = query.strip()
    lower = cleaned.lower()

    if len(cleaned) < 5 or len(cleaned.split()) < 2:
        return StructuredQuerySchema(
            intent="exploratory_survey",
            domain="unspecified",
            research_scope=cleaned,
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

    years = re.findall(r"\b(?:19|20)\d{2}\b", cleaned)
    time_constraints = f"Years referenced: {', '.join(years)}" if years else ""

    return StructuredQuerySchema(
        intent=intent,
        domain="general",
        entities=[],
        time_constraints=time_constraints,
        requirements=["Provide grounded findings with explicit citations."],
        research_scope=cleaned,
        needs_clarification=False,
        clarification_questions=[],
    )


def run(state: ResearchState, *, llm: Any = None) -> ResearchState:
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
        parsed = _heuristic_understand_query(query, uploaded_docs)

    structured_dict = parsed.model_dump()
    structured_dict["raw_query"] = query

    return {
        "agent_execution_results": [event],
        "structured_query": structured_dict,
        "needs_clarification": parsed.needs_clarification,
        "clarification_questions": parsed.clarification_questions,
        "completion_status": "awaiting_clarification" if parsed.needs_clarification else "planning",
    }
