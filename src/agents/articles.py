"""Turn selected source passages into a cited article or an explicit extractive brief."""

import json
import re
from datetime import date

from pydantic import BaseModel, Field

from src.llm import invoke_agent_llm


class Paragraph(BaseModel):
    heading: str = ""
    text: str
    findings: list[int] = Field(min_length=1)


class Article(BaseModel):
    paragraphs: list[Paragraph] = Field(min_length=2, max_length=10)


class SourceReview(BaseModel):
    supported_paragraphs: list[int]


def evidence_year(text: str) -> int:
    """Date a reported event conservatively. A forecast cannot establish current status."""
    if re.search(
        r"\b(will|would|expects?|expected|projected|plans?|planned|scheduled|forecast|"
        r"aims?|targets?|could|upcoming|set to|due to start|on the threshold)\b",
        text,
        re.I,
    ):
        return 0
    years = re.findall(r"\b(?:1[0-9]{3}|20\d{2})\b", text)
    return max((int(y) for y in years if int(y) <= date.today().year), default=0)


def milestone_year(text: str) -> int:
    """A date in a research question, study description or proposal is not a milestone."""
    if re.search(
        r"\b(?:this|our|the)\s+(?:paper|article|study|review|analysis|survey|project)\b"
        r"|\b(?:case study|study population|participants?|respondents?|questionnaire)\b"
        r"|\b(?:study|paper|article|survey|researchers?|authors?|we) "
        r"(?:investigat|examin|evaluat|assess|analy[sz]|review|compar|propos)",
        text,
        re.I,
    ):
        return 0
    # Look for a reported action or change, including irregular past-tense verbs.
    if not re.search(
        r"\b(?:\w{3,}ed|began|became|built|came|flew|grew|held|led|made|"
        r"ran|rose|saw|sent|set|took|won|was|were)\b",
        text,
        re.I,
    ):
        return 0
    return evidence_year(text)


def timeline_periods(statements) -> set[str]:
    """Use the same time boundary during research, verification and writing."""
    year = date.today().year
    return {
        "current" if y == year else "history" for text in statements if (y := milestone_year(text))
    }


def timeline_findings(claims: list[dict], limit: int, topic: str = "") -> list[dict]:
    """Keep milestones in order and reserve room for the latest dated evidence."""

    def priority(item):
        text = item["claim"]
        # Prefer self-contained descriptions over details that refer back to another event.
        return (
            topic.casefold() in text.casefold(),
            not text.startswith(("It ", "Following ")),
            -len(text),
        )

    by_year = {}
    for item in claims:
        year = milestone_year(item["claim"])
        if not year:
            continue
        previous = by_year.get(year)
        if not previous or priority(item) > priority(previous):
            by_year[year] = item
    years = sorted(by_year)
    if len(years) > limit:
        # Keep endpoints and fill the largest gaps first, even when one decade dominates.
        selected = {years[0], years[-1]}
        while len(selected) < limit:
            selected.add(max(years, key=lambda y: min(abs(y - other) for other in selected)))
        years = sorted(selected)
    return [by_year[y] for y in years]


def _quantities(text: str) -> set[tuple[str, str]]:
    """Keep signs and common units attached to the number they qualify."""
    return set(
        re.findall(
            r"([-+]?\d+(?:[.,]\d+)*)(?:\s*(%|[kMmµμnu]?s|min|[kMmG]?Wh?|km|kg|[kMGT]?[bB])(?!\w))?",
            text.replace("−", "-"),
        )
    )


def _matches_evidence(prose: str, evidence: list[str], *, strict_negation: bool = True) -> bool:
    """Reject invented numbers, injected citations/markup, and (optionally) negation flips."""
    if re.search(r"https?://|[\[\]<>#\n]", prose):
        return False
    original = " ".join(evidence)
    if not _quantities(prose) <= _quantities(original):
        return False
    if not strict_negation:
        return True
    negative = r"\b(?:no(?!\.?\s*\d)|not|never|without)\b|n['’]t\b"
    return bool(re.search(negative, prose, re.I)) == bool(re.search(negative, original, re.I))


def checked_paragraphs(
    draft: Article,
    facts: dict[int, dict],
    llm,
    *,
    timeline=False,
    allow_paraphrase: bool = False,
):
    """Review the eligible paragraphs and return only those supported by their own sources."""
    checks = []
    paragraphs = {}
    for number, block in enumerate(draft.paragraphs, 1):
        ids = set(block.findings)
        if not ids <= facts.keys() or not block.text.strip():
            continue
        evidence = [facts[i]["claim"] for i in sorted(ids)]
        prose = block.text if timeline else f"{block.heading} {block.text}"
        if timeline and (len(ids) != 1 or evidence_year(prose) != milestone_year(evidence[0])):
            continue
        if timeline and re.search(
            r"\b(current(?:ly)?|today|now|present day|latest)\b", prose, re.I
        ):
            if not any(evidence_year(line) == date.today().year for line in evidence):
                continue
        if allow_paraphrase:
            # A literal insertion/removal of "not" reverses the same sentence.
            # Other wording changes still go to the independent source reviewer.
            plain = block.text.strip().casefold()
            if any(
                plain != line.strip().casefold()
                and plain.replace(" not ", " ") == line.strip().casefold().replace(" not ", " ")
                for line in evidence
            ):
                continue
        if not _matches_evidence(prose, evidence, strict_negation=not allow_paraphrase):
            continue
        refs = sorted({sid for i in ids for sid in facts[i]["source_ids"]})
        checks.append({"number": number, "paragraph": prose, "evidence": evidence})
        paragraphs[number] = (block.heading, block.text, refs)
    if not checks or (not timeline and not allow_paraphrase and len(checks) < 2):
        return [], {}

    review, event = invoke_agent_llm(
        "article_review",
        "Paragraphs and sources: {checks}",
        {"checks": json.dumps(checks)},
        tier="fast",
        temperature=0,
        schema=SourceReview,
        llm=llm,
        fallback="Used cited extracts.",
    )
    if not review or not set(review.supported_paragraphs) <= paragraphs.keys():
        return [], event
    kept = [p for i, p in paragraphs.items() if i in review.supported_paragraphs]
    if timeline:
        return kept, event
    available = {sid for f in facts.values() for sid in f["source_ids"]}
    cited = {sid for _, _, refs in kept for sid in refs}
    if allow_paraphrase:
        if not kept:
            return [], event
        return kept, event
    if len(kept) < 2 or len(cited) < min(2, len(available)):
        return [], event
    return kept, event


def _timeline(facts, paragraphs):
    """Keep each approved event and quote the original for any missing year."""
    approved = {evidence_year(text): text for _, text, _ in paragraphs}
    entries = []
    previous = ""
    quoted = 0
    for fact in facts.values():
        year = milestone_year(fact["claim"])
        heading = "Recent developments" if year == date.today().year else "History and milestones"
        text = approved.get(year)
        if not text:
            text = f"“{fact['claim']}”"
            quoted += 1
        entries.append((heading if heading != previous else "", text, fact["source_ids"]))
        previous = heading
    return entries, quoted


def _extracts(facts):
    """Group original quotes by subject when synthesis is unavailable."""
    sections = {}
    for fact in facts.values():
        text = fact["claim"]
        if re.search(r"\b(found(?:ed|ing)|established|began|history|first|origins?)\b", text, re.I):
            heading = "Origins and milestones"
        elif re.search(r"\b(people|community|public|rescue|relief|education|health)\b", text, re.I):
            heading = "Impact on people"
        elif re.search(r"\b(research|study|findings|evidence|analysis)\b", text, re.I):
            heading = "Research findings"
        else:
            heading = "Background and developments"
        entries = sections.setdefault(heading, [])
        entries.append((heading if not entries else "", f"“{text}”", fact["source_ids"]))
    return [paragraph for entries in sections.values() for paragraph in entries]


def write_article(state, llm):
    """Return the body and the exact source IDs needed for the bibliography."""
    query = state["structured_query"]
    topic = query["article_topic"]
    timeline = query.get("timeline", False)
    claims = state["verified_claims"]
    limit = 4 if query.get("brief") else 16
    if timeline:
        claims = timeline_findings(claims, min(limit, 8), topic)
    facts = dict(enumerate(claims[:limit], 1))
    draft, event = invoke_agent_llm(
        "article",
        "Writing request: {query}\n{instructions}\nCurrent year: {year}\n"
        "Coverage limits: {gap}\nNumbered findings: {facts}",
        {
            "query": state["user_query"],
            "instructions": (
                "Write exactly one short paragraph per numbered event, in order. "
                "Use one finding ID per paragraph, keep its exact year in the text and "
                "leave headings blank. Do not add interpretations or other facts."
                if timeline
                else ""
            ),
            "year": date.today().year,
            "gap": state.get("verification_gap") or "None",
            "facts": json.dumps({i: f["claim"] for i, f in facts.items()}),
        },
        tier="primary",
        temperature=0.2,
        schema=Article,
        llm=llm,
        fallback="Used cited extracts.",
    )
    paragraphs = []
    lines = [f"# {topic}", ""]
    if draft:
        paragraphs, review = checked_paragraphs(draft, facts, llm, timeline=timeline)
        if review.get("status") in {"degraded", "failed"}:
            event = review
        if not paragraphs and not event.get("error_type"):
            event.update(
                status="degraded",
                reason="The draft failed its evidence check. Used cited extracts.",
            )
        elif paragraphs and len(paragraphs) < len(draft.paragraphs):
            event.update(
                status="degraded", reason="Paragraphs without full source support were omitted."
            )
    event["agent"] = "report"
    if timeline:
        paragraphs, quoted = _timeline(facts, paragraphs)
        if quoted:
            lines.extend(["*Source excerpts appear in quotation marks.*", ""])
            if not event.get("error_type"):
                event.update(
                    status="degraded", reason="Used cited extracts for unverified timeline entries."
                )
    elif not paragraphs:
        lines.extend(["*Source excerpts · The full article could not be verified.*", ""])
        paragraphs = _extracts(facts)

    cited = set()
    for heading, text, ids in paragraphs:
        if heading:
            lines.extend([f"## {heading}", ""])
        citations = " ".join(f"[{sid}]" for sid in ids)
        lines.extend([f"{text} {citations}", ""])
        cited.update(ids)
    return lines, cited, event
