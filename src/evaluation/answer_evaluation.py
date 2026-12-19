"""Answer grounding, citation integrity, and quality evaluation metrics."""

from __future__ import annotations

import re
from typing import Any

from src.graph.state import ResearchState

_CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")


def extract_inline_citations(report_text: str) -> list[str]:
    """Extract ordered unique citation IDs formatted like ``[source_id]``."""
    seen: list[str] = []
    for match in _CITATION_PATTERN.findall(report_text or ""):
        if match not in seen:
            seen.append(match)
    return seen


def compute_citation_validity(
    report_text: str,
    valid_source_ids: set[str],
) -> dict[str, Any]:
    """Measure how many inline citations match registered sources."""
    cited = extract_inline_citations(report_text)
    if not cited:
        return {
            "cited_ids": [],
            "valid_citations": [],
            "dangling_citations": [],
            "citation_precision": 0.0,
        }

    valid = [cid for cid in cited if cid in valid_source_ids]
    dangling = [cid for cid in cited if cid not in valid_source_ids]
    return {
        "cited_ids": cited,
        "valid_citations": valid,
        "dangling_citations": dangling,
        "citation_precision": round(len(valid) / len(cited), 4),
    }


def compute_grounding_coverage(
    verified_claims: list[dict[str, Any]],
    unsupported_claims: list[dict[str, Any]],
) -> float:
    """Compute fraction of extracted claims supported or partially supported by sources."""
    total = len(verified_claims) + len(unsupported_claims)
    if total == 0:
        return 0.0

    weighted = sum(
        0.5 if str(c.get("status")) == "partially_supported" else 1.0
        for c in verified_claims
    )
    return round(weighted / total, 4)


def evaluate_research_run(state: ResearchState) -> dict[str, Any]:
    """Evaluate a completed ``ResearchState`` for grounding and citation fidelity."""
    sources = state.get("sources") or []
    valid_ids = {str(s.get("source_id")) for s in sources if s.get("source_id")}
    verified = state.get("verified_claims") or []
    unsupported = state.get("unsupported_claims") or []
    contradictions = state.get("contradictions") or []
    final_answer = state.get("final_answer") or ""

    citation_stats = compute_citation_validity(final_answer, valid_ids)
    grounding_score = compute_grounding_coverage(verified, unsupported)

    return {
        "grounding_score": grounding_score,
        "citation_precision": citation_stats["citation_precision"],
        "valid_citations": citation_stats["valid_citations"],
        "dangling_citations": citation_stats["dangling_citations"],
        "verified_claims_count": len(verified),
        "unsupported_claims_count": len(unsupported),
        "contradictions_count": len(contradictions),
        "sources_count": len(sources),
        "report_word_count": len(final_answer.split()),
    }
