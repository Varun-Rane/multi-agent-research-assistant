"""Agent 9: Critical Review Agent."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from src.graph.state import ResearchState
from src.llm.model import LLMProviderError, get_llm_with_fallback
from src.llm.prompts import build_agent_prompt
from src.utils.logging_config import get_logger

logger = get_logger("agents.critic_agent")


class CriticReviewSchema(BaseModel):
    """Independent adversarial review output."""

    missing_perspectives: list[str] = Field(default_factory=list)
    weak_arguments: list[str] = Field(default_factory=list)
    comparison_fairness_issues: list[str] = Field(default_factory=list)
    recommended_followups: list[str] = Field(default_factory=list)
    requires_additional_research: bool = True


def _deterministic_critique(state: ResearchState) -> CriticReviewSchema:
    unsupported = state.get("unsupported_claims") or []
    contradictions = state.get("contradictions") or []
    sources = state.get("sources") or []

    missing: list[str] = []
    source_types = {s.get("type") for s in sources}
    if "academic" not in source_types:
        missing.append("Peer-reviewed academic perspective is absent.")
    if "web" not in source_types:
        missing.append("Up-to-date web / industry context is absent.")

    weak = [str(u.get("claim", "")) for u in unsupported if u.get("claim")]
    fairness = [str(c.get("description", "")) for c in contradictions if c.get("description")]
    followups = [
        f"Resolve unsupported claim: {claim[:120]}" for claim in weak[:3]
    ] + [
        f"Reconcile contradiction: {desc[:120]}" for desc in fairness[:2]
    ]
    if not followups:
        followups.append("Broaden source diversity across web and academic references.")

    return CriticReviewSchema(
        missing_perspectives=missing,
        weak_arguments=weak,
        comparison_fairness_issues=fairness,
        recommended_followups=followups,
        requires_additional_research=True,
    )


def run(state: ResearchState, *, llm: Any = None) -> dict[str, Any]:
    """Critically audit collected evidence and propose concrete next-iteration gaps."""
    next_iter = int(state.get("research_iteration", 0)) + 1

    review: CriticReviewSchema | None = None
    active_llm = llm
    if active_llm is None:
        try:
            active_llm = get_llm_with_fallback(tier="primary", temperature=0.2)
        except LLMProviderError:
            active_llm = None

    if active_llm is not None:
        try:
            prompt = build_agent_prompt(
                "critic",
                "Structured Query: {structured_query}\n"
                "Verified Claims: {verified}\n"
                "Unsupported Claims: {unsupported}\n"
                "Contradictions: {contradictions}\n"
                "Sources Count: {sources_count}",
            )
            structured = active_llm.with_structured_output(CriticReviewSchema)
            review = (prompt | structured).invoke(
                {
                    "structured_query": json.dumps(state.get("structured_query") or {}),
                    "verified": json.dumps((state.get("verified_claims") or [])[:10]),
                    "unsupported": json.dumps((state.get("unsupported_claims") or [])[:10]),
                    "contradictions": json.dumps((state.get("contradictions") or [])[:10]),
                    "sources_count": len(state.get("sources") or []),
                }
            )
        except Exception as exc:
            logger.warning("LLM critical review failed (%s); using deterministic critique.", exc)

    if review is None:
        review = _deterministic_critique(state)

    feedback = review.model_dump()
    feedback["iteration"] = next_iter
    feedback["gaps"] = (
        review.recommended_followups
        or review.missing_perspectives
        or ["Collect stronger corroborating sources."]
    )

    return {
        "research_iteration": next_iter,
        "critic_feedback": feedback,
        "completion_status": "reviewing",
        "agent_execution_results": [
            {
                "agent": "critic",
                "status": "completed",
                "iteration": next_iter,
                "followups_count": len(review.recommended_followups),
            }
        ],
    }
