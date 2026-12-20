"""Agent 8: Evidence Verification Agent."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.llm import invoke_agent_llm
from src.state import EVIDENCE_FIELDS, ResearchState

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


_STOP_WORDS = set(
    "a about across an analysis analyze and are as at be between by can compare data describe "
    "do does evaluate explain for from give how in into is it me of on or please provide "
    "research show summarize tell that the their this to using vs was what when where which "
    "attached uploaded my much many file clarification "
    "why with would".split()
)


def _terms(text: str) -> set[str]:
    terms = set(re.findall(r"[^\W_]+", text.casefold())) - _STOP_WORDS
    if "average" in terms:
        terms.remove("average")
        terms.add("mean")
    return terms


def _normalize(text: str) -> str:
    # Case matters for units such as MW and mW.
    return " ".join(text.split()).removesuffix(".")


def _is_statement(line: str) -> bool:
    """Skip questions, including quoted ones, and standalone Markdown code examples."""
    if not line or re.search(r"\?(?:\W|$)", line):
        return False
    return not re.fullmatch(r"`[^`]+`[.,]?", line)


def _passages(item: dict[str, Any]) -> list[str]:
    """Use original text or computed values. Agent summaries may span several sources."""
    if item.get("agent") == "data_analysis" and {"row_count", "column_count"} <= item.keys():
        name = item.get("file_name", "Dataset")
        columns = ", ".join(str(c) for c in (item.get("columns") or [])[:20])
        dimensions = (
            f"Dataset {name} has {item['row_count']} rows and {item['column_count']} columns."
        )
        facts = [f"{dimensions} Columns include {columns}." if columns else dimensions]
        for column, stats in (item.get("numeric_summary") or {}).items():
            for metric in ("mean", "min", "max", "median", "std", "count"):
                if metric in stats:
                    facts.append(f"The {metric} of {column} in {name} is {stats[metric]}.")
        return facts

    for field in ("excerpt", "abstract", "content", "text", "snippet"):
        text = item.get(field)
        if isinstance(text, str) and text.strip():
            lines = re.split(r"(?<=[.!?])\s+|\n+", text)
            return [line.strip() for line in lines if _is_statement(line.strip())]
    return []


def _collect_passages(
    state: ResearchState, items: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, bool]], list[ClaimAssessment]]:
    """Index relevant passages per registered source. Values flag outdated passages."""
    sources = {
        str(src["source_id"]): src
        for src in state.get("sources", [])
        if src.get("source_id") and not src.get("is_stub")
    }
    terms = _terms(state.get("user_query", ""))
    required = 2 if len(terms) >= 2 else 1
    current_year = datetime.now(UTC).year
    passages: dict[str, dict[str, bool]] = {}
    candidates = []
    seen = set()
    for item in items:
        sid = str(item.get("source_id") or "").strip()
        source = sources.get(sid)
        if item.get("is_stub"):
            continue
        raw = _passages(item)
        matches = [p for p in raw if len(_terms(p) & terms) >= required]
        if not source or any(
            source.get(k) and item.get(k) and source[k] != item[k] for k in ("url", "page")
        ):
            reason = "Missing or inconsistent registered source."
        elif not raw:
            reason = "No original passage or computed profile was available."
        elif not matches:
            reason = "The cited material lacks relevant query terms."
        else:
            stale = any(
                isinstance(year, int) and current_year - year > 5
                for year in (item.get("year"), source.get("year"))
            )
            matches.sort(key=lambda p: len(_terms(p) & terms), reverse=True)
            passages.setdefault(sid, {}).update(dict.fromkeys(matches, stale))
            # Overlapping chunks may repeat a sentence on the same document page.
            location = (source.get("file_path") or sid, source.get("page"), matches[0])
            if location in seen:
                continue
            seen.add(location)
            candidates.append(
                ClaimAssessment(
                    claim=matches[0],
                    status="verified",
                    source_ids=[sid],
                    rationale="Relevant passage from a registered source.",
                )
            )
            continue
        candidates.append(
            ClaimAssessment(
                claim=str(raw[0] if raw else item.get("summary") or "Missing evidence")[:400],
                status="unsupported",
                rationale=reason,
            )
        )
    return passages, candidates


def check_claims(claims: list[ClaimAssessment], passages: dict) -> tuple[list, list]:
    """Compare every claim with the original passage and keep only supporting citations."""
    index = {
        (sid, _normalize(text)): stale
        for sid, texts in passages.items()
        for text, stale in texts.items()
    }
    verified, unsupported = [], []
    for claim in claims:
        key = _normalize(claim.claim)
        ids = [sid for sid in dict.fromkeys(claim.source_ids) if (sid, key) in index]
        entry = claim.model_dump()
        entry["source_ids"] = ids
        if claim.status != "unsupported" and not ids:
            entry.update(status="unsupported", rationale="No matching relevant cited passage.")
        elif ids and (claim.is_potentially_outdated or all(index[sid, key] for sid in ids)):
            entry["is_potentially_outdated"] = True
            if claim.status == "verified":
                entry.update(status="partially_supported", rationale="Potentially dated evidence.")
        bucket = verified if entry["status"] == "verified" else unsupported
        if entry not in bucket:
            bucket.append(entry)
    return verified, unsupported


def assess_passages(query: str, passages: dict, llm):
    """Limit the model request to three passages per source and forty in total."""
    evidence = []
    for sid, texts in passages.items():
        for text, stale in list(texts.items())[:3]:
            if len(text) <= 1200:
                evidence.append({"source_id": sid, "passage": text, "potentially_outdated": stale})
        if len(evidence) >= 40:
            break

    if not evidence:
        return None, {"agent": "verification", "status": "completed"}
    return invoke_agent_llm(
        "verification",
        "User Query: {query}\nCollected Evidence:\n{evidence}",
        {"query": query, "evidence": json.dumps(evidence[:40])},
        tier="primary",
        temperature=0.0,
        schema=VerificationSchema,
        fallback="Used extractive evidence checks.",
        llm=llm,
    )


def verify(state: ResearchState, *, llm: Any = None) -> ResearchState:
    """Check extractive claims against the same evidence on both verification paths."""
    items = []
    for field in EVIDENCE_FIELDS:
        items.extend(state.get(field, []))
    passages, candidates = _collect_passages(state, items)
    assessment, event = assess_passages(state["user_query"], passages, llm)
    if assessment is None:
        assessment = VerificationSchema(claims=candidates)
    if not assessment.claims:
        assessment.claims.append(
            ClaimAssessment(
                claim="No verifiable claims were found for this query.",
                status="unsupported",
                rationale="No eligible evidence or verification result.",
            )
        )

    verified, unsupported = check_claims(assessment.claims, passages)
    contradictions = []
    for conflict in assessment.contradictions:
        ids = [sid for sid in dict.fromkeys(conflict.conflicting_source_ids) if sid in passages]
        if len(ids) < 2:
            event.update(status="degraded", reason="Could not trace a reported contradiction.")
            assessment.evidence_sufficient = False
            continue
        contradictions.append({**conflict.model_dump(), "conflicting_source_ids": ids})
    sufficient = (
        assessment.evidence_sufficient and bool(verified) and not unsupported and not contradictions
    )
    return {
        "verified_claims": verified,
        "unsupported_claims": unsupported,
        "contradictions": contradictions,
        "current_route": "sufficient" if sufficient else "needs_more_research",
        "completion_status": "verifying",
        "agent_execution_results": [
            {
                **event,
                "verified_count": len(verified),
                "unsupported_count": len(unsupported),
                "contradiction_count": len(contradictions),
                "disclaimer": "Extractive matching checks source support and query relevance only.",
            }
        ],
    }
