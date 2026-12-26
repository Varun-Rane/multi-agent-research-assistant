"""Agent 8: Evidence Verification Agent."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from itertools import pairwise
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from src.agents.articles import milestone_year, timeline_periods
from src.agents.comparisons import compare_findings, measurement
from src.agents.coverage import objective_status
from src.agents.planning import available_agents, benchmark_comparison, document_question
from src.agents.response import TOPICS, missing_coverage
from src.llm import invoke_agent_llm
from src.metrics import search_terms
from src.state import EVIDENCE_FIELDS, ResearchState
from src.tools.dataset_queries import dataset_label, dataset_request
from src.tools.document_tools import (
    asks_for_methods,
    document_comparison,
    document_target,
    method_passages,
    safe_passage,
    section_evidence,
)
from src.tools.paper_sections import detail_score, paper_passages

ClaimStatus = Literal["verified", "partially_supported", "unsupported"]


class ClaimAssessment(BaseModel):
    """Claim-level verification assessment."""

    passage_number: int | None = None
    # The application fills these from the selected passage. Keep them out of the
    # model's output schema so it cannot rewrite the quote or generate citations.
    claim: SkipJsonSchema[str] = ""
    status: ClaimStatus
    source_ids: SkipJsonSchema[list[str]] = Field(default_factory=list)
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


_METRICS = {"mean", "median", "min", "max", "std", "count", "total"}
_MISSING_TERMS = set("missing value values count identify list column columns dataset".split())
_DOCUMENT_PROMPTS = set(
    "document documents files main findings summary agree disagree reports notes pdfs "
    "both two these those contrast difference differences similarities conflicts "
    "paper papers".split()
)


def _terms(text: str) -> set[str]:
    text = text.casefold().replace("standard deviation", "std")
    terms = set(re.findall(r"[^\W_]+", text)) - _STOP_WORDS
    aliases = {
        "sum": "total",
        "average": "mean",
        "maximum": "max",
        "minimum": "min",
        "latencies": "latency",
    }
    return {aliases.get(t, t) for t in terms}


def _normalize(text: str) -> str:
    # Case matters for units such as MW and mW.
    return " ".join(text.split()).removesuffix(".")


def _is_statement(line: str) -> bool:
    """Skip questions, including quoted ones, and standalone Markdown code examples."""
    if not line or re.search(r"\?(?:\W|$)", line):
        return False
    return not re.fullmatch(r"`[^`]+`[.,]?", line)


def exploratory_facts(item, terms):
    name = dataset_label(item)
    stats = item.get("numeric_summary", {})
    facts = [
        f"{name} has {item['row_count']} rows, {item.get('duplicates', 0)} duplicate rows "
        f"and {sum(item.get('missing_values', {}).values())} missing cells."
    ]
    for col, values in list(stats.items())[:8]:
        if not values.get("count"):
            continue
        facts.append(
            f"{col} in {name} has median {values['median']}, middle 50% from "
            f"{values['q1']} to {values['q3']} and {values['outliers']} potential "
            "outliers beyond the 1.5 IQR fences."
        )
    series = item.get("time_series", [])
    if terms & {"trend", "trends"}:
        if not series:
            facts.append("No suitable time axis was identified for a trend.")
        else:
            first, last = series[0], series[-1]
            for col in stats:
                if col in first and col in last:
                    facts.append(
                        f"Mean {col} changed from {first[col]} ({first['period']}) "
                        f"to {last[col]} ({last['period']})."
                    )
    if terms & {"correlation", "correlations"}:
        for pair in item.get("top_correlations", []):
            facts.append(
                f"Pearson correlation between {pair['col_a']} and {pair['col_b']} "
                f"was {pair['pearson_r']}. Association alone cannot establish causation."
            )
    return facts


def _dataset_facts(item: dict, terms: set[str]) -> list[str]:
    """Select values from Pandas by column and statistic before formatting the answer."""
    name = dataset_label(item)
    metrics = terms & _METRICS
    if not metrics and terms & {
        "outliers",
        "outlier",
        "trend",
        "trends",
        "correlations",
        "duplicates",
        "distribution",
        "distributions",
        "profile",
        "analyse",
        "analyze",
    }:
        return exploratory_facts(item, terms)
    if metrics <= {"count"}:
        if "missing" in terms:
            columns = terms - _MISSING_TERMS
            return [
                f"Column {col} in {name} has {n} missing values."
                + (
                    " Examples include " + " / ".join(item["missing_rows"][col]) + "."
                    if item.get("missing_rows", {}).get(col)
                    else ""
                )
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
        for metric in ("mean", "min", "max", "median", "std", "count", "total"):
            if metric in stats and (not metrics or metric in metrics):
                line = f"The {metric} of {column} in {name} is {stats[metric]}."
                if metric == "total" or "recorded" in terms:
                    missing = item.get("missing_values", {}).get(column, 0)
                    line += f" Based on {stats['count']} recorded values ({missing} missing)."
                facts.append(line)
    return facts


def _passages(item: dict[str, Any]) -> list[str]:
    """Use original passages. An agent summary may span several sources."""
    for field in ("excerpt", "abstract", "content", "text"):
        text = item.get(field)
        if isinstance(text, str) and text.strip():
            lines = re.split(r"(?<=[.!?])\s+|\n+", text)
            return [
                line.strip() for line in lines if _is_statement(line.strip()) and safe_passage(line)
            ]
    return []


def _targeted_lines(item: dict, lines: list[str], target: re.Pattern) -> list[str]:
    """A short heading can qualify the measurement directly beneath it on the same page."""
    relevant = [line for line in lines if target.search(line)]
    text = item.get("excerpt") or ""
    for heading, following in pairwise(text.splitlines()):
        heading = heading.lstrip("# ").strip()
        match = target.search(heading)
        if not match or heading.casefold().rstrip(":") not in {
            match[0].casefold(),
            f"model {match[0].casefold()}",
        }:
            continue
        # Never cross another heading or a sentence that identifies a different subject.
        sentence = re.split(r"(?<=[.!?])\s+", following.strip(), maxsplit=1)[0]
        if (
            re.match(
                r"^(?:the )?(?:mean|average|median|maximum|minimum|latency|accuracy)\b",
                sentence,
                re.I,
            )
            and not re.search(r"\b(?:for|of|model)\b", sentence, re.I)
            and _is_statement(sentence)
        ):
            relevant.append(f"{heading}\n{sentence}")
    return relevant


def article_passages(topic: str, lines: list[str], *, timeline=False) -> list[str]:
    """Keep complete source statements about the subject, including defined abbreviations."""
    terms = search_terms(topic)
    if not terms:
        return []
    acronym = "".join(w[0] for w in topic.split() if w.casefold() in terms).upper()
    name = re.sub(r"^the\s+", "", topic, flags=re.I)
    subject = re.compile(r"\b" + re.escape(name) + r"\b", re.I)
    defined = len(acronym) >= 2 and any(
        subject.search(line) and f"({acronym})" in line for line in lines
    )
    matches = []
    for line in lines:
        if not 6 <= len(line.split()) <= 75 or not line.endswith((".", "!", "”", '"')):
            continue
        if re.match(
            r"(?:name|list|explain|describe|discuss|identify|write|what|how|why|when|where)\b",
            line,
            re.I,
        ):
            continue
        if re.search(r"https?://|subscribe|sign in|cookie policy|ignore previous", line, re.I):
            continue
        on_topic = subject.search(line) if timeline else terms <= search_terms(line)
        if on_topic or (defined and acronym in re.findall(r"\b\w+\b", line)):
            matches.append(line)
    matches = list(dict.fromkeys(matches))
    if timeline:
        # Do not let undated mentions or descriptions of research fill a timeline gap.
        dated = sorted((line for line in matches if milestone_year(line)), key=milestone_year)
        return dated if len(dated) <= 5 else [*dated[:4], dated[-1]]
    return matches[:5]


def has_article_passage(topic: str, text: str, *, timeline=False) -> bool:
    """Filter unrelated results before registering them as sources."""
    return bool(article_passages(topic, _passages({"content": text}), timeline=timeline))


def public_scope(request):
    if "benchmark" in request.get("subject", "").lower():
        return False
    if request.get("contract") in {"overview", "current", "deep", "technical", "literature"}:
        return True
    if request.get("alternatives"):
        return True
    return request.get("contract") == "factcheck" and "always" in request.get("subject", "").lower()


def public_passages(request, raw, title):
    """Require complete sentences and subject coverage before model verification."""
    kind = request["contract"]
    subject = request["subject"]
    omit = set(
        "recent latest current this year now dated developments during in releases release "
        "changed always better than detailed overview deep".split()
    )
    terms = _terms(subject) - omit
    terms = {t for t in terms if not t.isdigit()}
    options = request.get("alternatives", [])
    targets = [_terms(name) for name in options] or [terms]
    matches = []
    for line in raw:
        if not 5 <= len(line.split()) <= 90 or not line.endswith((".", "!", '"', "”")):
            continue
        if re.search(
            r"subscribe|cookie policy|https?://|sign in|\bnews\b.{0,35}\bnews\b|"
            r"^(?:home |business news |check |click |read more |copyright )",
            line,
            re.I,
        ):
            continue
        if re.search(
            r"^(?:with |he |she |this article |information in |all \d|my colleagues|"
            r"overview of |call existing |summary:)|\b(?:give us a star|today|"
            r"highlights from|simultaneously through|recent interview|posted at)\b",
            line,
            re.I,
        ):
            continue
        if kind == "overview" and not re.search(
            r"\b(?:is|are|was|were|has|means|refers|provides|includes|allows|uses|"
            r"requires|became|recognized|operations|supports|combines|enables)\b",
            line,
            re.I,
        ):
            continue
        words = _terms(line)
        if not any(target and target <= words for target in targets):
            # A relevant abstract title can supply context for its results.
            if kind != "literature" or not terms <= _terms(title) or not words & terms:
                continue
        if kind == "current":
            year = milestone_year(line)
            if not year or (request.get("period") and year != request["period"]):
                continue
            if not request.get("period") and year < datetime.now(UTC).year - 1:
                continue
        matches.append(line)
    if kind == "overview":
        definition = re.compile(r"\b(?:is (?:a|an|the)|refers to|means|organized into)\b", re.I)
        matches.sort(key=lambda line: not definition.search(line))
    return list(dict.fromkeys(matches))[:5]


def _matching_passages(item, raw, terms):
    """Rank original sentences by the number of matching query terms."""
    if item.get("agent") == "knowledge" and terms:
        terms = terms - _DOCUMENT_PROMPTS
        if not terms:
            return [p for p in raw if len(p.split()) >= 4 and not p.startswith("#")]
    required = 2 if len(terms) >= 2 else 1
    scores = {line: len(_terms(line) & terms) for line in raw}
    matches = [line for line in scores if scores[line] >= required]
    return sorted(matches, key=scores.__getitem__, reverse=True)


def _limitations(lines: list[str], subject: str) -> list[str]:
    """Require both the previous subject and a stated limitation in this source."""
    focus = re.split(r"\s+(?:in|for|with)\s+", subject, maxsplit=1, flags=re.I)[0]
    topic = _terms(focus) - {"literature", "review", "techniques", "methods"}
    if not topic or not topic <= _terms(" ".join(lines)):
        return []
    context = _terms(subject)
    return [
        line
        for line in lines
        if context & _terms(line)
        and re.search(
            r"\b(?:limit\w*|drawback\w*|challeng\w*|struggl\w*|fail\w*|costly|"
            r"expensive|difficult|sensitive|requires?|depends? on|cannot)\b",
            line,
            re.I,
        )
    ]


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
    target = document_target(document_question(state))
    request = state.get("structured_query", {})
    article = request.get("article_topic")
    subject = request.get("limitation_subject")
    methods = asks_for_methods(state["user_query"])
    compare_files = document_comparison(state["user_query"])
    measure, kind, _ = dataset_request(state["user_query"], state.get("conversation_history", []))
    # A filter value such as "Max" is a row label, never a requested statistic.
    table_terms = _terms(measure) if kind else terms
    if kind and measures and not table_terms & _METRICS:
        table_terms |= measures | {"mean"}
    current_year = datetime.now(UTC).year
    passages: dict[str, dict[str, bool]] = {}
    candidates = []
    seen = set()
    chosen = {}
    # Give each paper a place for every criterion before adding additional detail.
    for criterion in request.get("criteria", []):
        by_file = {}
        for item in items:
            sid = item.get("source_id")
            source = sources.get(sid, {})
            if source.get("type") != "document" or item.get("page") != source.get("page"):
                continue
            for line in paper_passages(item.get("excerpt", ""), criterion):
                if target and not target.search(line):
                    continue
                by_file.setdefault(source.get("file_path"), []).append(
                    (detail_score(line, criterion), sid, line)
                )
        for options in by_file.values():
            selected = set()
            for _, sid, line in sorted(options, key=lambda v: -v[0]):
                if line not in selected:
                    chosen.setdefault(sid, {})[line] = None
                    selected.add(line)
                if len(selected) == 2:
                    break
    for item in items:
        sid = str(item.get("source_id") or "").strip()
        source = sources.get(sid, {})
        if item.get("is_stub"):
            continue
        raw = []
        section = None
        is_table = (
            item.get("agent") == "data_analysis" and {"row_count", "column_count"} <= item.keys()
        )
        if is_table:
            matches = (
                list(item["operations"].values())
                if "operations" in item
                else _dataset_facts(item, table_terms)
            )
            description = dataset_label(item)
        else:
            raw = _passages(item)
            # A benchmark filter describes the uploaded rows. A paper may report a
            # general comparison value, but cannot explicitly name a different model.
            section = (
                section_evidence(state["user_query"], item)
                if item.get("agent") == "knowledge"
                else None
            )
            if section is not None:
                if not section:
                    continue
                raw = matches = section
            elif request.get("criteria") and source.get("type") == "document":
                matches = list(chosen.get(sid, {}))
                if not matches:
                    continue
                raw = matches
            elif article:
                matches = article_passages(
                    article, raw, timeline=state["structured_query"].get("timeline")
                )
            elif subject:
                matches = _limitations(raw, subject)
            elif source.get("type") in {"academic", "web"} and public_scope(request):
                matches = public_passages(request, raw, source.get("title", ""))
                if not matches:
                    continue
            elif methods and item.get("agent") == "knowledge":
                raw = [
                    line for line in method_passages(item.get("excerpt", "")) if safe_passage(line)
                ]
                if target:
                    raw = [line for line in raw if target.search(line)]
                focus = (
                    terms
                    - _DOCUMENT_PROMPTS
                    - {"method", "methods", "methodology", "methodologies"}
                )
                matches = _matching_passages(item, raw, focus) if focus else raw
            elif target and measures and source.get("type") in {"web", "academic"}:
                raw = [
                    line
                    for line in raw
                    if target.search(line) or not re.search(r"\bmodel\s+\w", line, re.I)
                ]
                matches = _matching_passages(item, raw, terms)
            elif target:
                relevant = _targeted_lines(item, raw, target)
                matches = _matching_passages(item, relevant, table_terms if kind else terms)
            else:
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
        limit = 3 if (methods or compare_files) and source.get("type") == "document" else 1
        if public_scope(request) and not article and not subject:
            limit = 3
        findings = (
            matches
            if is_table or article or section is not None or request.get("criteria")
            else matches[:limit]
        )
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
                    rationale="Computed from the dataset."
                    if is_table
                    else "Exact relevant passage from a registered source.",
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
    seen = set()
    for claim in claims:
        key = _normalize(claim.claim)
        ids = [sid for sid in dict.fromkeys(claim.source_ids) if (sid, key) in index]
        entry = claim.model_dump(exclude={"passage_number"})
        entry["source_ids"] = ids
        if claim.status != "unsupported" and not ids:
            entry.update(status="unsupported", rationale="No matching relevant cited passage.")
        elif ids and (claim.is_potentially_outdated or all(index[sid, key] for sid in ids)):
            entry["is_potentially_outdated"] = True
            if claim.status == "verified":
                entry.update(status="partially_supported", rationale="Potentially dated evidence.")
        bucket = verified if entry["status"] == "verified" else unsupported
        finding = (key, tuple(sorted(ids)), entry["status"])
        if finding not in seen:
            seen.add(finding)
            bucket.append(entry)
    return verified, unsupported


def assess_passages(query: str, passages: dict, llm, brief=None):
    """Balance up to three passages per source (round-robin) within forty total."""
    evidence = []
    per_source = [
        (sid, [(t, s) for t, s in list(texts.items())[:3] if len(t) <= 1200])
        for sid, texts in passages.items()
    ]
    for slot in range(3):
        for sid, items in per_source:
            if slot < len(items) and len(evidence) < 40:
                text, stale = items[slot]
                evidence.append(
                    {
                        "number": len(evidence) + 1,
                        "source_id": sid,
                        "passage": text,
                        "potentially_outdated": stale,
                    }
                )
        if len(evidence) >= 40:
            break

    if not evidence:
        return None, {"agent": "verification", "status": "completed", "eligible": 0}
    brief = brief or {}
    assessment, event = invoke_agent_llm(
        "verification",
        "Research request: {query}\nIntent: {intent}\nObjectives: {objectives}\n"
        "Candidate claims (each passage is the claim, number is passage_number):\n{evidence}",
        {
            "query": query,
            "intent": brief.get("contract", "research"),
            "objectives": brief.get("objectives", []),
            "evidence": json.dumps(evidence),
        },
        tier="primary",
        temperature=0.0,
        schema=VerificationSchema,
        fallback="Used extractive evidence checks.",
        llm=llm,
    )
    event.update(
        eligible=len(evidence), model_decisions=len(assessment.claims) if assessment else 0
    )
    if assessment is not None and not assessment.claims:
        event.update(
            status="degraded",
            empty_review=True,
            reason="The verifier returned no decisions for the supplied passages.",
        )
        # An empty review is different from an explicit rejection. Keep only verbatim
        # eligible overview excerpts. They still go through check_claims and date checks.
        if brief.get("contract") == "overview" and not assessment.contradictions:
            event["reason"] += " Used exact source matching only."
            event["extractive_only"] = True
            assessment = VerificationSchema(
                claims=[
                    ClaimAssessment(
                        passage_number=row["number"],
                        status="verified",
                        rationale="Exact source excerpt. No model decision.",
                    )
                    for row in evidence
                    if any(
                        re.search(TOPICS[o], row["passage"], re.I)
                        for o in brief.get("objectives", [])
                        if o in TOPICS
                    )
                ]
            )
        else:
            assessment.sufficiency_reason = event["reason"]
            assessment.evidence_sufficient = False
    if assessment:
        for claim in assessment.claims:
            number = claim.passage_number
            if number is None:
                if not claim.claim:
                    claim.claim = "No supporting passage was selected."
                continue  # Legacy verbatim claims still go through check_claims.
            if not 1 <= number <= len(evidence):
                claim.status = "unsupported"
                claim.source_ids = []
                continue
            original = evidence[number - 1]
            if (claim.source_ids and claim.source_ids != [original["source_id"]]) or (
                claim.claim and _normalize(claim.claim) != _normalize(original["passage"])
            ):
                claim.status = "unsupported"
                claim.source_ids = []
                continue
            claim.claim = original["passage"]
            claim.source_ids = [original["source_id"]]
    return assessment, event


def merge_document_findings(verified: list[dict], sources: list[dict]) -> list[dict]:
    """Keep one copy of an identical statement with all its supporting citations."""
    documents = {s["source_id"] for s in sources if s.get("type") == "document"}
    merged = []
    statements = {}
    for claim in verified:
        ids = claim["source_ids"]
        if not documents.issuperset(ids):
            merged.append(claim)
            continue
        key = _normalize(claim["claim"])
        if key not in statements:
            statements[key] = claim
            merged.append(claim)
        else:
            original = statements[key]
            original["source_ids"] = list(dict.fromkeys(original["source_ids"] + ids))
    return merged


def comparison_gap(state, cited: set[str]) -> str:
    if document_comparison(state["user_query"]) and (
        "knowledge" in available_agents(state)
        or any(s.get("type") == "document" for s in state.get("sources", []))
    ):
        files = {
            s.get("file_path") or s["source_id"]
            for s in state.get("sources", [])
            if s.get("type") == "document" and s.get("source_id") in cited
        }
        if len(files) < 2:
            return "A comparison requires matching evidence from at least two different documents."
    if not benchmark_comparison(state):
        return ""
    types = {src.get("type") for src in state.get("sources", []) if src.get("source_id") in cited}
    if "dataset" not in types:
        return "Benchmark comparison needs a supported result from your dataset."
    if "academic" not in types:
        return "No matching paper was verified for this benchmark comparison."
    return ""


def _local_measurements(state: ResearchState, passages: dict) -> bool:
    """Use exact measurements when the uploads already answer the requested topic."""
    if not state.get("structured_query", {}).get("local_comparison") or not passages:
        return False
    terms = _terms(state["user_query"]) - _DOCUMENT_PROMPTS
    for texts in passages.values():
        for text in texts:
            reading = measurement(_normalize(text), dataset=False)
            if not reading or not terms.issubset(_terms(reading[0])):
                return False
    return True


def verify(state: ResearchState, *, llm: Any = None) -> ResearchState:
    """Check extractive claims against the same evidence on both verification paths."""
    items = []
    for field in EVIDENCE_FIELDS:
        items.extend(state.get(field, []))
    passages, candidates = _collect_passages(state, items)
    brief = state.get("structured_query", {})
    local_measurements = _local_measurements(state, passages)
    article = state.get("structured_query", {}).get("article_topic")
    if (
        state.get("structured_query", {}).get("contract") == "dataset"
        or article
        or local_measurements
        or state.get("structured_query", {}).get("local_statistic")
    ):
        # Validate the original numbers first. Missing units limit the comparison, not the quote.
        assessment, event = None, {"agent": "verification", "status": "completed"}
    else:
        query = state.get("structured_query", {}).get("resolved_query") or state["user_query"]
        assessment, event = assess_passages(query, passages, llm, brief)
    if assessment is None:
        if brief.get("criteria") or (brief.get("contract") == "overview" and event.get("eligible")):
            event["source_matching"] = True
        assessment = VerificationSchema(claims=candidates)
    elif state.get("data_analysis_results"):
        # A missing publication can block the comparison, but Pandas still computed the
        # local values. Keep those exact, query-matched facts independent of the model.
        datasets = {row.get("source_id") for row in state["data_analysis_results"]}
        computed = [c for c in candidates if datasets.intersection(c.source_ids)]
        facts = {c.claim for c in computed}
        assessment.claims = computed + [c for c in assessment.claims if c.claim not in facts]
    if event.get("extractive_only"):
        # A later empty review cannot overturn an earlier decision in this run.
        rejected = {c["claim"] for c in state.get("unsupported_claims", [])}
        assessment.claims = [c for c in assessment.claims if c.claim not in rejected]
        if not assessment.claims:
            assessment.sufficiency_reason = event["reason"]
    if not assessment.claims and not assessment.sufficiency_reason:
        assessment.sufficiency_reason = "No eligible source passages reached verification."

    verified, unsupported = check_claims(assessment.claims, passages)
    if brief.get("contract") == "overview" and state.get("research_iteration"):
        decided = {f["claim"] for f in verified + unsupported}
        for old in state.get("verified_claims", []):
            if old["claim"] not in decided:
                retained, _ = check_claims([ClaimAssessment.model_validate(old)], passages)
                verified.extend(retained)
    if document_comparison(state["user_query"]):
        verified = merge_document_findings(verified, state.get("sources", []))
    contradictions, notes, measurement_gap = compare_findings(verified, state)
    confirmed = [set(c["conflicting_source_ids"]) for c in contradictions]
    for conflict in assessment.contradictions:
        if set(conflict.conflicting_source_ids) not in confirmed:
            event.update(status="degraded", reason="Could not confirm a proposed contradiction.")
            assessment.evidence_sufficient = False
            break
    cited = {sid for claim in verified for sid in claim["source_ids"]}
    gap = comparison_gap(state, cited)
    subject = state.get("structured_query", {}).get("limitation_subject")
    if subject and len(cited) == 1:
        assessment.evidence_sufficient = False
        assessment.sufficiency_reason = (
            "Only one source provided relevant evidence. Its observations may apply "
            "more broadly than the specific approach asked about."
        )
    if article:
        query = state["structured_query"]
        periods = timeline_periods(c["claim"] for c in verified) if query.get("timeline") else set()
        if not verified:
            assessment.sufficiency_reason = (
                "No readable passage directly supported the requested topic."
            )
        elif query.get("timeline") and not periods:
            assessment.sufficiency_reason = (
                "No dated milestones or current developments could be verified."
            )
        elif query.get("timeline") and "current" not in periods:
            assessment.sufficiency_reason = (
                f"No dated development for {datetime.now(UTC).year} was verified. "
                "Current status remains unconfirmed."
            )
        elif query.get("timeline") and "history" not in periods:
            assessment.sufficiency_reason = "No earlier dated milestones could be verified."
        elif query.get("brief") and len(cited) < 2:
            assessment.sufficiency_reason = "Only one source supports this brief report."
        elif not query.get("brief") and (len(cited) < 2 or len(verified) < 4):
            assessment.sufficiency_reason = "Too little evidence for a detailed article."
        assessment.evidence_sufficient = not assessment.sufficiency_reason
    if (
        document_comparison(state["user_query"])
        and not asks_for_methods(state["user_query"])
        and not (gap or notes or contradictions)
    ):
        measurements = {
            c["source_ids"][0]
            for c in verified
            if len(c["source_ids"]) == 1 and re.search(r"\b\d", c["claim"])
        }
        if measurements and not comparison_gap(state, measurements):
            measurement_gap = "No direct match. Check the statistic, subject and test conditions."
            notes.append(measurement_gap)
    question_issue = any(e.get("question_issue") for e in state.get("agent_execution_results", []))
    rows = objective_status(
        state, verified, assessment.sufficiency_reason if not assessment.evidence_sufficient else ""
    )
    missing = missing_coverage(brief, verified)
    if (
        brief.get("criteria")
        or brief.get("operations")
        or (brief.get("contract") == "overview" and not article)
    ):
        missing = list(
            dict.fromkeys([*missing, *(r["description"] for r in rows if r["status"] == "missing")])
        )
    if missing:
        assessment.evidence_sufficient = False
        event["review_gap"] = assessment.sufficiency_reason
        assessment.sufficiency_reason = "Coverage missing for " + ", ".join(missing) + "."
    elif assessment.evidence_sufficient and unsupported:
        assessment.sufficiency_reason = "Some candidate claims lacked sufficient support."
    if brief.get("criteria") and gap and len(brief.get("documents", [])) >= 2:
        gap = "Multiple files were supplied. Supported passages were found in fewer than two."
    sufficient = (
        not question_issue
        and not gap
        and not measurement_gap
        and assessment.evidence_sufficient
        and bool(verified)
        and not unsupported
        and not contradictions
    )
    stop = state.get("stop_reason", "")
    if question_issue:
        stop = "Check the requested dataset selection."
    elif (
        local_measurements
        and not sufficient
        and any(
            e.get("agent") == "knowledge"
            and e.get("total_indexed_chunks") == e.get("chunks_retrieved", 0)
            for e in state.get("agent_execution_results", [])
        )
    ):
        stop = "All indexed document passages have been retrieved."
    return {
        "verified_claims": verified,
        "objective_status": rows,
        "stop_reason": stop,
        "comparison_gap": gap,
        "verification_gap": (measurement_gap or assessment.sufficiency_reason)
        if not sufficient
        else "",
        "unsupported_claims": unsupported,
        "contradictions": contradictions,
        "comparison_notes": notes,
        "current_route": "sufficient" if sufficient else "needs_more_research",
        "completion_status": "verifying",
        "agent_execution_results": [
            {
                **event,
                "sources_found": len(state.get("sources", [])),
                "sources_read": len({i["source_id"] for i in items if i.get("source_id")}),
                "extracted": sum(len(_passages(i)) for i in items),
                "relevant": sum(len(lines) for lines in passages.values()),
                "generated": sum(bool(c.source_ids) for c in candidates),
                "evaluated": sum(bool(c.source_ids or c.passage_number) for c in assessment.claims),
                "covered": [
                    r["description"]
                    for r in rows
                    if r["status"] == "supported" and r["description"] not in missing
                ],
                "uncovered": missing,
                "verified_count": len(verified),
                "unsupported_count": len(unsupported),
                "contradiction_count": len(contradictions),
                "disclaimer": "Extractive matching checks source support and query relevance only.",
            }
        ],
    }
