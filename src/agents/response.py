"""Shape checked evidence for the reader. Derive factual statements only from cited inputs."""

import re
from pathlib import Path

from src.agents.comparisons import retrieval_result
from src.tools.paper_sections import detail_score, paper_passages

SECTIONS = {
    "overview": "Overview, Background, Key aspects, Conclusion",
    "deep": "Executive summary, Scope, Methods, Findings, Analysis, Limitations, Conclusion",
    "comparison": "Criteria, Differences, Trade-offs, Conditional recommendation",
    "literature": "Question, Scope, Themes, Methods, Findings, Disagreements, Research gaps",
    "technical": "Concept, Architecture, Implementation, Example, Trade-offs, Practical guidance",
    "document": "Direct answer, Supporting evidence, Limitations",
    "dataset": "Dataset overview, Data quality, Statistics, Interpretation",
    "factcheck": "Claim, Verdict, Supporting evidence, Contrary evidence, Confidence limits",
    "current": "Time window, Dated findings, Implications, Current status and uncertainty",
    "combined": "Local results, Published evidence, Comparison, Interpretation, Limitations",
}

TOPICS = {
    "overview": r"\b(?:(?:is|serves as) (?:the|an?)|refers to|defined as|means|are defined)\b",
    "history": r"\b(?:19\d\d|founded|established|history|origins?)\b",
    "organization": r"\b(?:organi[sz]\w+|commands?|structure|divisions?)\b",
    "roles": (
        r"\b(?:roles?|operations?|responsibilities|tasked|mandate|mission|"
        r"responsible|duties|protects?)\b"
    ),
    "methods": r"\b(?:methods?|stud(y|ies)|survey|approach|framework|evaluat\w+|propos\w+)\b",
    "findings": r"\b(?:results?|found|show\w*|improv\w+|outperform\w*|achiev\w+|\d+%)",
    "limitations": r"\b(?:limit\w*|risk\w*|challeng\w*|fail\w*|cost|requires?|depends?|cannot)\b",
    "architecture": r"\b(?:architect\w*|components?|layers?|pipeline|nodes?|modules?)\b",
    "implementation": r"\b(?:implement\w*|deploy\w*|configur\w*|install\w*|build\w*)\b",
    "impact": r"\b(?:impact|led to|resulted|allow\w*|enabl\w*|reduc\w*|increas\w*)\b",
    "trade-offs": r"\b(?:trade.off|unlike|whereas|requires?|depends?|cost|however)\b",
}


def missing_coverage(brief, findings):
    """Screen for uncovered topics before deciding whether another search can help."""
    kind = brief.get("contract")
    if brief.get("article_topic") or kind not in {
        "overview",
        "comparison",
        "technical",
        "literature",
        "deep",
        "current",
    }:
        return []
    text = " ".join(f["claim"] for f in findings)
    if not text:
        return brief.get("objectives") or [brief.get("subject", "the requested topic")]
    missing = []
    for objective in brief.get("objectives", []):
        if objective in {
            "key aspects",
            "background",
            "development",
            "event date",
            "alternatives",
            "use cases",
        }:
            continue
        pattern = TOPICS.get(objective, re.escape(objective))
        if not re.search(pattern, text, re.I):
            missing.append(objective)
    if kind in {"deep", "literature"} and len({s for f in findings for s in f["source_ids"]}) < 2:
        missing.append("independent studies")
    return missing


def refs(ids):
    return " ".join(f"[{sid}]" for sid in dict.fromkeys(ids))


def cited(fact):
    return f"{fact['claim']} {refs(fact['source_ids'])}"


def verdict(state):
    question = state["user_query"].lower()
    facts = state["verified_claims"]
    if state.get("contradictions"):
        return "Conflicting evidence. The sources disagree, so the claim remains unresolved."
    ids = {sid for f in facts for sid in f["source_ids"]}
    if len(ids) == 1 and "recall" in question:
        requested = re.search(r"(\d+(?:\.\d+)?)%\s+recall\b", question)
        result = retrieval_result([f["claim"] for f in facts])
        if requested and result:
            hits, size, k, percent = result
            label = "Supported" if float(requested[1]) == percent else "Contradicted"
            return (
                f"**{label} for top-{k} retrieval.** The study reports {hits}/{size} "
                f"({percent}%). This verdict is limited to its test set. {refs(ids)}"
            )
    if "latency" in question:
        for f in facts:
            if re.search(r"no latency measurement|latency was not measured", f["claim"], re.I):
                return (
                    f"**Insufficient evidence.** Latency was not measured. {refs(f['source_ids'])}"
                )
    if "always" in question:
        return (
            "**Insufficient evidence for a universal claim.** A result for one task, cost "
            "measure or evaluation setup cannot establish superiority across every use case."
        )
    return "**Insufficient evidence.** The available passages do not settle the exact claim."


def reader_sections(state, paragraphs):
    """Keep checked prose, with concise source text only where synthesis is missing."""
    brief = state["structured_query"]
    facts = state["verified_claims"]
    sections = []
    for heading, text, ids in paragraphs:
        if heading:
            sections.extend(["## " + heading, ""])
        sections.extend([text + " " + refs(ids), ""])
    if brief.get("operations"):
        for profile in state.get("data_analysis_results", []):
            sid = profile["source_id"]
            checked = {f["claim"] for f in facts if sid in f["source_ids"]}
            for key, text in profile.get("operations", {}).items():
                if text in checked:
                    sections.extend([f"**{key.capitalize()}** · {text} [{sid}]", ""])
        return sections
    criteria = brief.get("criteria")
    if criteria:
        sources = {s["source_id"]: s for s in state["sources"]}
        docs = brief.get("documents", [])
        compare = brief.get("local_comparison")
        if compare:
            sections.extend(
                [
                    "## Comparison by criterion",
                    "",
                    "| Criterion | " + " | ".join(cell(Path(p).name) for p in docs) + " |",
                    "| --- |" + " --- |" * len(docs),
                ]
            )
        used = set()
        for criterion in criteria:
            cells = []
            for doc in docs:
                options = [
                    (f["claim"], sid)
                    for f in facts
                    for sid in f["source_ids"]
                    if str(Path(sources[sid].get("file_path", ""))) == doc
                    and paper_passages(f["claim"], criterion)
                ]
                if not options:
                    cells.append("No supported passage")
                    continue
                line, sid = max(
                    options, key=lambda pair: (pair not in used, detail_score(pair[0], criterion))
                )
                used.add((line, sid))
                # Brackets inside a paper are its bibliography, not application citation IDs.
                quote = re.sub(r"\[([\w.:-]+)\]", r"〔\1〕", line)
                page = sources[sid].get("page")
                locator = f"p. {page} " if page else ""
                cells.append(f"“{cell(quote)}” {locator}[{sid}]")
            label = criterion[0].upper() + criterion[1:]
            if compare:
                sections.append("| " + label + " | " + " | ".join(cells) + " |")
            elif not any(paper_passages(text, criterion) for _, text, _ in paragraphs):
                sections.extend(["## " + label, "", *cells, ""])
        return sections
    if paragraphs:
        return sections
    if brief.get("contract") == "overview":
        for aspect in brief.get("objectives", []):
            pattern = TOPICS.get(aspect, re.escape(aspect))
            matches = [f for f in facts if re.search(pattern, f["claim"], re.I)]
            if matches:
                sections.extend(["## " + aspect.capitalize(), "", cited(matches[0]), ""])
                facts = [f for f in facts if f != matches[0]]
    return sections


def direct_answer(state, paragraphs):
    facts = state.get("verified_claims", [])
    brief = state.get("structured_query", {})
    kind = brief.get("contract")
    if kind == "factcheck":
        return verdict(state)
    if not facts:
        return (
            state.get("comparison_gap") or state.get("verification_gap") or "No verified findings."
        )
    if state.get("contradictions"):
        return "Conflicting evidence. " + state["contradictions"][0]["description"]
    if state.get("comparison_notes"):
        return state["comparison_notes"][0]
    if (
        brief.get("operations")
        or brief.get("criteria")
        or (kind == "overview" and not brief.get("article_topic"))
    ):
        sections = reader_sections(state, paragraphs)
        if sections:
            label = (
                ""
                if paragraphs or brief.get("operations")
                else "*Source excerpts · Full synthesis unavailable.*\n\n"
            )
            return label + "\n".join(sections).strip()
    if paragraphs:
        _, text, ids = paragraphs[0]
        return text + " " + refs(ids)
    if kind == "comparison" and brief.get("alternatives"):
        parts = []
        for name in brief["alternatives"]:
            options = [f for f in facts if name.lower() in f["claim"].lower()]
            if options:
                option = min(
                    options, key=lambda f: (not f["claim"].startswith(name), len(f["claim"]))
                )
                parts.append(f"**{name}** · {cited(option)}")
            else:
                parts.append(f"**{name}** · No matching evidence.")
        return "\n\n".join(parts)
    if kind == "dataset":
        return "\n\n".join(cited(f) for f in facts[:6])
    if kind == "document":
        result = retrieval_result([f["claim"] for f in facts])
        if result:
            n, size, k, rate = result
            return f"Top-{k} retrieval succeeded for {n}/{size} questions ({rate}%). " + refs(
                [sid for f in facts for sid in f["source_ids"]]
            )
        if all("not a real publication" in f["claim"].lower() for f in facts):
            return "These files describe synthetic benchmarks. " + refs(
                [sid for f in facts for sid in f["source_ids"]]
            )
    return "Source excerpt · " + cited(facts[0])


def cell(value):
    return " ".join(str(value).split()).replace("|", r"\|")


def evidence_table(state):
    """Use source metadata for labels. Keep even identical findings tied to all their sources."""
    brief = state["structured_query"]
    kind = brief["contract"]
    sources = {s["source_id"]: s for s in state["sources"]}
    facts = state["verified_claims"]
    if kind == "literature":
        lines = [
            "## Papers reviewed",
            "",
            "| Paper and publication details | Access | Evidence |",
            "| --- | --- | --- |",
        ]
        seen = set()
        for fact in facts:
            for sid in fact["source_ids"]:
                if sid in seen:
                    continue
                seen.add(sid)
                source = sources[sid]
                authors = ", ".join((source.get("authors") or [])[:3])
                details = " · ".join(
                    str(x)
                    for x in (
                        source.get("title"),
                        authors,
                        source.get("venue"),
                        source.get("published") or source.get("year"),
                    )
                    if x
                )
                lines.append(
                    f"| {cell(details)} | {source.get('access', 'unknown')} | {cell(cited(fact))} |"
                )
        return lines
    if kind == "comparison" and brief.get("alternatives"):
        lines = [
            "## Comparison by documented capabilities and constraints",
            "",
            "| Option | Capability or use | Trade-offs |",
            "| --- | --- | --- |",
        ]
        for name in brief["alternatives"]:
            matches = [f for f in facts if name.casefold() in f["claim"].casefold()]
            limit = next(
                (f for f in matches if re.search(TOPICS["trade-offs"], f["claim"], re.I)), None
            )
            other = next((f for f in matches if f != limit), None)
            lines.append(
                f"| {cell(name)} | {cell(cited(other)) if other else 'Unverified'} | "
                f"{cell(cited(limit)) if limit else 'Unverified'} |"
            )
        return lines
    if brief.get("local_comparison"):
        lines = [
            "## Document comparison",
            "",
            "| Document and page | Supporting evidence |",
            "| --- | --- |",
        ]
        for f in facts:
            labels = [sources[sid].get("title") or sid for sid in f["source_ids"]]
            lines.append(f"| {cell(', '.join(labels))} | {cell(cited(f))} |")
        return lines
    return []


def response_sections(state, paragraphs):
    brief = state["structured_query"]
    kind = brief["contract"]
    facts = state["verified_claims"]
    lines = []
    if kind == "factcheck":
        lines.extend(["## Verdict", "", verdict(state), ""])
    if not facts:
        return lines
    if brief.get("operations") or brief.get("criteria"):
        return reader_sections(state, paragraphs)
    if kind == "current":
        period = brief.get("period") or "Recent events with explicit dates"
        lines.extend(
            [
                f"## Time window · {period}",
                "",
                "Event dates come from the text of the cited passages.",
                "",
            ]
        )
    if kind == "deep":
        lines.extend(
            [
                "## Scope and method",
                "",
                brief["subject"],
                "",
                "The review screens retrieved passages against these objectives — "
                + ", ".join(brief["objectives"])
                + ".",
                "",
            ]
        )
    if kind == "literature":
        lines.extend(
            [
                "## Review scope",
                "",
                brief["subject"],
                "",
                "Evidence is limited to the retrieved abstracts. Full papers were not reviewed.",
                "",
            ]
        )
    table = evidence_table(state)
    if table:
        lines.extend([*table, ""])
    if paragraphs:
        for heading, text, ids in paragraphs:
            if heading:
                lines.extend([f"## {heading}", ""])
            lines.extend([text + " " + refs(ids), ""])
    elif kind == "dataset":
        lines.extend(
            ["## Verified findings · Computed results", "", *["- " + cited(f) for f in facts]]
        )
    elif kind in {"overview", "deep", "technical"}:
        aspects = (
            ("overview", "architecture", "implementation", "methods", "findings", "limitations")
            if kind == "technical"
            else (
                "overview",
                "history",
                "organization",
                "roles",
                "methods",
                "findings",
                "limitations",
            )
        )
        remaining = list(facts)
        for aspect in (*aspects, "other evidence"):
            items = [f for f in remaining if re.search(TOPICS.get(aspect, "."), f["claim"], re.I)]
            if items:
                lines.extend(["", "## " + aspect.capitalize(), ""])
                lines.extend("- " + cited(f) for f in items[:3])
                remaining = [f for f in remaining if f not in items]
    elif not table or kind in {"literature", "comparison"}:
        headings = {
            "current": "Dated findings",
            "document": "Supporting passages",
            "factcheck": "Evidence and caveats",
            "literature": "Methods and findings",
            "combined": "Local and external evidence",
            "technical": "Technical evidence",
            "deep": "Research findings",
            "overview": "Overview",
        }
        seen = set()
        start = len(lines)
        for f in facts:
            if f["claim"] not in seen and not any(cited(f) in row for row in table):
                lines.append("- " + cited(f))
                seen.add(f["claim"])
        if seen:
            lines[start:start] = ["## " + headings.get(kind, "Verified findings"), ""]
    if kind == "comparison" and not paragraphs:
        lines.extend(
            [
                "",
                "## Conditional recommendation",
                "",
                "A recommendation needs comparable evidence on the decision criteria. "
                "The retrieved descriptions alone do not establish a preferred option.",
            ]
        )
    if kind == "literature" and not paragraphs:
        lines.extend(
            [
                "",
                "## Research gaps",
                "",
                "The available abstracts cannot establish whether evaluation conditions "
                "were comparable. Differences between methods remain unresolved.",
            ]
        )
    return lines
