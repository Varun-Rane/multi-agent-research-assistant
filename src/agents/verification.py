"""Agent 8: Evidence Verification Agent."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.agents.planning import benchmark_comparison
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


_METRICS = {"mean", "median", "min", "max", "std", "count"}
_MISSING_TERMS = set("missing value values count column columns dataset".split())
_DOCUMENT_PROMPTS = set(
    "document documents files main findings summary agree disagree reports notes".split()
)


def _terms(text: str) -> set[str]:
    text = text.casefold().replace("standard deviation", "std")
    terms = set(re.findall(r"[^\W_]+", text)) - _STOP_WORDS
    aliases = {"average": "mean", "maximum": "max", "minimum": "min", "latencies": "latency"}
    return {aliases.get(t, t) for t in terms}


def _normalize(text: str) -> str:
    # Case matters for units such as MW and mW.
    return " ".join(text.split()).removesuffix(".")


def _is_statement(line: str) -> bool:
    """Skip questions, including quoted ones, and standalone Markdown code examples."""
    if not line or re.search(r"\?(?:\W|$)", line):
        return False
    return not re.fullmatch(r"`[^`]+`[.,]?", line)


def _dataset_facts(item: dict, terms: set[str]) -> list[str]:
    """Select values from Pandas by column and statistic before formatting the answer."""
    name = item.get("file_name", "Dataset")
    metrics = terms & _METRICS
    if metrics <= {"count"}:
        if "missing" in terms:
            columns = terms - _MISSING_TERMS
            return [
                f"Column {col} in {name} has {n} missing values."
                for col, n in item.get("missing_values", {}).items()
                if not columns or _terms(col) & columns
            ]
        if terms & {"rows", "columns"}:
            columns_text = ", ".join(map(str, item.get("columns", [])[:20]))
            size = (
                f"Dataset {name} has {item['row_count']} rows and {item['column_count']} columns."
            )
            return [f"{size} Columns include {columns_text}." if columns_text else size]
        if "correlation" in terms:
            return [
                f"The Pearson correlation between {p['col_a']} and {p['col_b']} "
                f"in {name} is {p['pearson_r']}."
                for p in item.get("top_correlations", [])
                if terms == {"correlation"} or terms & _terms(f"{p['col_a']} {p['col_b']}")
            ]

    if not terms:
        return []
    facts = []
    requested = terms - _METRICS
    for column, stats in item.get("numeric_summary", {}).items():
        # A filename such as latency.csv cannot turn another column into latency.
        if requested and not _terms(column) & requested:
            continue
        for metric in ("mean", "min", "max", "median", "std", "count"):
            if metric in stats and (not metrics or metric in metrics):
                facts.append(f"The {metric} of {column} in {name} is {stats[metric]}.")
    return facts


def _passages(item: dict[str, Any]) -> list[str]:
    """Use original passages. An agent summary may span several sources."""
    for field in ("excerpt", "abstract", "content", "text", "snippet"):
        text = item.get(field)
        if isinstance(text, str) and text.strip():
            lines = re.split(r"(?<=[.!?])\s+|\n+", text)
            return [line.strip() for line in lines if _is_statement(line.strip())]
    return []


def _matching_passages(item, raw, terms):
    """Rank original sentences by the number of matching query terms."""
    if item.get("agent") == "knowledge" and terms and terms <= _DOCUMENT_PROMPTS:
        return [p for p in raw if len(p.split()) >= 4 and not p.startswith("#")]
    required = 2 if len(terms) >= 2 else 1
    scores = {line: len(_terms(line) & terms) for line in raw}
    matches = [line for line in scores if scores[line] >= required]
    return sorted(matches, key=scores.__getitem__, reverse=True)


def _benchmark_metrics(state: ResearchState, terms: set[str]) -> set[str]:
    """Find requested measures, or use numeric columns for a broad dataset comparison."""
    if not benchmark_comparison(state):
        return set()
    measures = set()
    for table in state.get("data_analysis_results", []):
        for column in table.get("numeric_summary", {}):
            measures.update(_terms(column))
    return (measures & terms) or measures


def _query_terms(state: ResearchState) -> tuple[set[str], set[str]]:
    """Resolve short follow-ups and broad benchmark questions against current columns."""
    terms = _terms(state.get("user_query", ""))
    # "What about the maximum?" can reuse the previous column name, never its value.
    if terms and terms <= _METRICS:
        for message in reversed(state.get("conversation_history", [])):
            if message.get("role") == "user":
                terms |= _terms(message.get("content", "")) - _METRICS
                break
    measures = _benchmark_metrics(state, terms)
    if measures and not terms & _METRICS and not terms & {"rows", "columns", "correlation"}:
        terms |= measures | {"mean"}
    return terms, measures


def _collect_passages(
    state: ResearchState, items: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, bool]], list[ClaimAssessment]]:
    """Index relevant passages per registered source. Values flag outdated passages."""
    sources = {
        str(src["source_id"]): src
        for src in state.get("sources", [])
        if src.get("source_id") and not src.get("is_stub")
    }
    terms, measures = _query_terms(state)
    current_year = datetime.now(UTC).year
    passages: dict[str, dict[str, bool]] = {}
    candidates = []
    seen = set()
    for item in items:
        sid = str(item.get("source_id") or "").strip()
        source = sources.get(sid, {})
        if item.get("is_stub"):
            continue
        raw = []
        is_table = (
            item.get("agent") == "data_analysis" and {"row_count", "column_count"} <= item.keys()
        )
        if is_table:
            matches = _dataset_facts(item, terms)
            description = item.get("file_name", "Dataset")
        else:
            raw = _passages(item)
            matches = _matching_passages(item, raw, terms)
            description = raw[0] if raw else item.get("summary") or "Missing evidence"
        if measures and source.get("type") == "academic":
            # A paper naming the model alone cannot substantiate a quantitative comparison.
            matches = [
                p for p in matches if measures & _terms(p) and re.search(r"\b\d+(?:\.\d+)?\b", p)
            ]
        if not source or any(
            source.get(k) and item.get(k) and source[k] != item[k] for k in ("url", "page")
        ):
            reason = "Missing or inconsistent registered source."
        elif not is_table and not raw:
            reason = "No original passage or computed profile was available."
        elif not matches:
            reason = "No matching passage or requested measurement was found."
        else:
            reason = ""
        if reason:
            candidates.append(
                ClaimAssessment(
                    claim=str(description)[:400], status="unsupported", rationale=reason
                )
            )
            continue

        stale = any(
            isinstance(year, int) and current_year - year > 5
            for year in (item.get("year"), source.get("year"))
        )
        passages.setdefault(sid, {}).update(dict.fromkeys(matches, stale))
        # Overlapping chunks may repeat a sentence on the same document page.
        findings = matches if is_table else matches[:1]
        for text in findings:
            location = (source.get("file_path") or sid, source.get("page"), text)
            if location in seen:
                continue
            seen.add(location)
            candidates.append(
                ClaimAssessment(
                    claim=text,
                    status="verified",
                    source_ids=[sid],
                    rationale="Relevant passage from a registered source.",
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


def numeric_conflicts(verified: list[dict]) -> list[dict]:
    """Flag like-for-like sentences that differ only in one quantity, preserving units."""
    observations = {}
    conflicts = []
    for claim in verified:
        text = _normalize(claim["claim"])
        match = re.fullmatch(r"(.+ (?:is|was|were|reached) )(-?\d+(?:\.\d+)?)([^\d]*)", text)
        if not match:
            continue
        prefix, number, unit = match.groups()
        key = (prefix, unit)
        sid = claim["source_ids"][0]
        previous, other = observations.setdefault(key, (number, sid))
        if other != sid and float(previous) != float(number):
            conflicts.append(
                {
                    "topic": "Conflicting measurements",
                    "description": f"{prefix}{previous}{unit} [{other}] vs {number}{unit} [{sid}].",
                    "conflicting_source_ids": [other, sid],
                }
            )
    return conflicts


def comparison_gap(state, cited: set[str]) -> str:
    if not benchmark_comparison(state):
        return ""
    types = {src.get("type") for src in state.get("sources", []) if src.get("source_id") in cited}
    if "dataset" not in types:
        return "Benchmark comparison needs a supported result from your dataset."
    if "academic" not in types:
        return "No matching paper was verified for this benchmark comparison."
    return ""


def verify(state: ResearchState, *, llm: Any = None) -> ResearchState:
    """Check extractive claims against the same evidence on both verification paths."""
    items = []
    for field in EVIDENCE_FIELDS:
        items.extend(state.get(field, []))
    passages, candidates = _collect_passages(state, items)
    assessment, event = assess_passages(state["user_query"], passages, llm)
    if assessment is None:
        assessment = VerificationSchema(claims=candidates)
    elif state.get("data_analysis_results"):
        # A missing publication can block the comparison, but Pandas still computed the
        # local values. Keep those exact, query-matched facts independent of the model.
        datasets = {row.get("source_id") for row in state["data_analysis_results"]}
        computed = [c for c in candidates if datasets.intersection(c.source_ids)]
        facts = {c.claim for c in computed}
        assessment.claims = computed + [c for c in assessment.claims if c.claim not in facts]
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
    if not contradictions:
        contradictions = numeric_conflicts(verified)
    cited = {sid for claim in verified for sid in claim["source_ids"]}
    gap = comparison_gap(state, cited)
    sufficient = (
        not gap
        and assessment.evidence_sufficient
        and bool(verified)
        and not unsupported
        and not contradictions
    )
    return {
        "verified_claims": verified,
        "comparison_gap": gap,
        "verification_gap": assessment.sufficiency_reason if not sufficient else "",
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
