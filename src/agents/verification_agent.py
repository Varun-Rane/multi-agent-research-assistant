"""Agent 8: Evidence Verification Agent."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.graph.state import ResearchState
from src.llm.model import LLMProviderError, get_llm_with_fallback
from src.llm.prompts import build_agent_prompt
from src.utils.logging_config import get_logger

logger = get_logger("agents.verification_agent")

ClaimStatus = Literal["verified", "partially_supported", "unsupported"]


class ClaimAssessment(BaseModel):
    """Claim-level verification assessment."""

    claim: str
    status: ClaimStatus
    source_ids: list[str] = Field(default_factory=list)
    rationale: str = ""
    is_potentially_outdated: bool = False


class ContradictionItem(BaseModel):
    """Detected contradiction across collected sources."""

    topic: str
    description: str
    conflicting_source_ids: list[str] = Field(default_factory=list)


class VerificationSchema(BaseModel):
    """Structured output from the Evidence Verification Agent."""

    claims: list[ClaimAssessment] = Field(default_factory=list)
    contradictions: list[ContradictionItem] = Field(default_factory=list)
    evidence_sufficient: bool = True
    sufficiency_reason: str = ""


def _gather_evidence_items(state: ResearchState) -> list[dict[str, Any]]:
    return (
        list(state.get("rag_evidence") or [])
        + list(state.get("web_evidence") or [])
        + list(state.get("academic_evidence") or [])
        + list(state.get("data_analysis_results") or [])
    )


def _deterministic_verify(
    evidence_items: list[dict[str, Any]],
    sources: list[dict[str, Any]],
) -> VerificationSchema:
    """Deterministic fallback verifying source linkage and flagging stale years."""
    valid_source_ids = {
        str(s.get("source_id")) for s in sources if s.get("source_id")
    }
    current_year = datetime.now(UTC).year
    claims: list[ClaimAssessment] = []

    for item in evidence_items:
        sid = str(item.get("source_id") or "")
        summary = str(item.get("summary") or item.get("excerpt") or "").strip()
        if not summary:
            continue

        year = item.get("year")
        is_stale = isinstance(year, int) and (current_year - year) > 5

        if sid and sid in valid_source_ids:
            status: ClaimStatus = "partially_supported" if is_stale else "verified"
            rationale = (
                f"Linked to source '{sid}', though publication year {year} may be dated."
                if is_stale
                else f"Directly linked to collected source '{sid}'."
            )
            source_ids = [sid]
        else:
            status = "unsupported"
            rationale = "Evidence item lacked a matching registered source_id."
            source_ids = []

        claims.append(
            ClaimAssessment(
                claim=summary[:400],
                status=status,
                source_ids=source_ids,
                rationale=rationale,
                is_potentially_outdated=is_stale,
            )
        )

    verified_count = sum(1 for c in claims if c.status == "verified")
    sufficient = verified_count > 0 and all(c.status != "unsupported" for c in claims)
    return VerificationSchema(
        claims=claims,
        contradictions=[],
        evidence_sufficient=sufficient,
        sufficiency_reason=(
            "Collected evidence items map to registered sources."
            if sufficient
            else "Insufficient verified claims or missing source references."
        ),
    )


def run(state: ResearchState, *, llm: Any = None) -> dict[str, Any]:
    """Audit collected evidence for claim grounding, contradictions, and staleness."""
    evidence_items = _gather_evidence_items(state)
    sources = list(state.get("sources") or [])
    valid_source_ids = {str(s.get("source_id")) for s in sources if s.get("source_id")}

    if not evidence_items:
        return {
            "verified_claims": [],
            "unsupported_claims": [
                {
                    "claim": "No evidence items were collected for the query.",
                    "status": "unsupported",
                    "source_ids": [],
                    "rationale": "All evidence buckets are empty.",
                }
            ],
            "contradictions": [],
            "current_route": "needs_more_research",
            "completion_status": "verifying",
        }

    assessment: VerificationSchema | None = None
    active_llm = llm
    if active_llm is None:
        try:
            active_llm = get_llm_with_fallback(tier="primary", temperature=0.0)
        except LLMProviderError:
            active_llm = None

    if active_llm is not None:
        try:
            compact_evidence = [
                {
                    "source_id": item.get("source_id"),
                    "agent": item.get("agent"),
                    "year": item.get("year"),
                    "summary": str(
                        item.get("summary") or item.get("excerpt") or ""
                    )[:600],
                }
                for item in evidence_items[:20]
            ]
            prompt = build_agent_prompt(
                "verification",
                "User Query: {query}\n"
                "Available Source IDs: {source_ids}\n"
                "Collected Evidence:\n{evidence}",
            )
            structured = active_llm.with_structured_output(VerificationSchema)
            assessment = (prompt | structured).invoke(
                {
                    "query": state.get("user_query", ""),
                    "source_ids": sorted(valid_source_ids),
                    "evidence": json.dumps(compact_evidence, indent=2),
                }
            )
        except Exception as exc:
            logger.warning("LLM verification failed (%s); using deterministic check.", exc)

    if assessment is None:
        assessment = _deterministic_verify(evidence_items, sources)

    verified_claims: list[dict[str, Any]] = []
    unsupported_claims: list[dict[str, Any]] = []
    for claim in assessment.claims:
        # Enforce ground-truth source_id validation even on LLM output
        checked_ids = [sid for sid in claim.source_ids if sid in valid_source_ids]
        entry = claim.model_dump()
        entry["source_ids"] = checked_ids
        if not checked_ids and entry["status"] == "verified":
            entry["status"] = "unsupported"
            entry["rationale"] = (
                f"{entry['rationale']} (Downgraded: cited source_ids not found in sources.)"
            ).strip()

        if entry["status"] == "unsupported":
            unsupported_claims.append(entry)
        else:
            verified_claims.append(entry)

    contradictions = [c.model_dump() for c in assessment.contradictions]
    is_sufficient = (
        assessment.evidence_sufficient
        and len(verified_claims) > 0
        and len(unsupported_claims) == 0
        and len(contradictions) == 0
    )

    return {
        "verified_claims": verified_claims,
        "unsupported_claims": unsupported_claims,
        "contradictions": contradictions,
        "current_route": "sufficient" if is_sufficient else "needs_more_research",
        "completion_status": "verifying",
        "agent_execution_results": [
            {
                "agent": "verification",
                "status": "completed",
                "verified_count": len(verified_claims),
                "unsupported_count": len(unsupported_claims),
                "contradiction_count": len(contradictions),
                "disclaimer": (
                    "Verification is a heuristic source-matching assessment "
                    "and not a mathematical proof of correctness."
                ),
            }
        ],
    }
