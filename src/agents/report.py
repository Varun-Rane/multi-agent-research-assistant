"""Agent 10: Report Generation Agent with Markdown, PDF, and DOCX export."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.agents.articles import Article, checked_paragraphs, timeline_findings, write_article
from src.agents.response import SECTIONS, TOPICS, direct_answer, missing_coverage, response_sections
from src.agents.verification import comparison_gap
from src.llm import _is_placeholder_secret, current_settings, invoke_agent_llm
from src.metrics import extract_inline_citations
from src.state import CompletionStatus, ResearchState
from src.tools.dataset_queries import dataset_label
from src.tools.document_tools import export_report_files
from src.tools.web_search import clean_title


def _format_references(sources: list[dict[str, Any]]) -> list[str]:
    if not sources:
        return ["- No external or document sources recorded."]
    lines: list[str] = []
    for src in sources:
        sid = src.get("source_id", "unknown")
        filename = Path(src.get("file_path") or "").name
        raw_title = src.get("title") or filename or "Untitled source"
        title = (
            clean_title(raw_title, src.get("url") or "") if src.get("type") == "web" else raw_title
        )
        extra = f" — {src['url']}" if src.get("url") else ""
        page = src.get("page")
        if page is not None and not title.endswith(f"(p. {page})"):
            extra += f" · Page {page}"
        lines.append(f"- **[{sid}]** {title}{extra}")
    return lines


def dataset_table(ds: dict) -> list[str]:
    rows = str(ds["row_count"])
    if ds.get("scope"):
        rows += f" of {ds['total_rows']}"
    lines = [
        f"### {dataset_label(ds)} [{ds['source_id']}]",
        f"Rows · {rows}  |  Columns · {ds['column_count']}",
    ]
    numeric = ds.get("numeric_summary") or {}
    if not numeric:
        return lines

    lines.extend(
        [
            "",
            "| Column | Count | Mean | Std | Min | Median | Max |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for column, stats in numeric.items():
        cells = [str(column), str(stats.get("count", 0))]
        for metric in ("mean", "std", "min", "median", "max"):
            cells.append(str(stats.get(metric, "-")))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_report(state: ResearchState, highlight_count: int, paragraphs=()) -> str:
    """Publish original findings in the selected order, with their own references."""
    query = state.get("user_query", "Research Request")
    verified = state.get("verified_claims") or []
    unsupported = state.get("unsupported_claims") or []
    contradictions = state.get("contradictions") or []
    cited = {sid for item in verified for sid in item.get("source_ids", [])}
    # Report each cited table once, including when reopening older checkpoints.
    data_results = {
        ds["source_id"]: ds
        for ds in state.get("data_analysis_results", [])
        if ds.get("source_id") in cited and "row_count" in ds and "column_count" in ds
    }
    lines = [f"# Research Report: {query}", ""]
    if subject := state.get("structured_query", {}).get("limitation_subject"):
        lines.extend([f"## Limitations of {subject}", ""])
        if state.get("verification_gap"):
            lines.extend([state["verification_gap"], ""])
    notes = state.get("comparison_notes", [])
    if contradictions or notes:
        lines.extend(["## Comparison", ""])
        for conflict in contradictions:
            lines.append(f"- **{conflict['topic']}** · {conflict['description']}")
        gap = state.get("verification_gap")
        if gap and len(verified) == 2 and len(notes) == 1 and notes[0].startswith(gap):
            # The two original measurements and their citations are listed directly below.
            lines.append(gap)
        else:
            lines.extend(f"- {note}" for note in notes)
        if contradictions:
            lines.append(
                "The sources disagree. Check the cited conditions before choosing a value."
            )
        lines.append("")

    brief = state.get("structured_query", {})
    if brief.get("contract"):
        lines.extend(response_sections(state, paragraphs))
        if gap := state.get("verification_gap") or state.get("comparison_gap"):
            if gap not in "\n".join(lines):
                lines.extend(["", "## Coverage", "", gap])
    elif paragraphs:
        cited = set()
        for heading, text, ids in paragraphs:
            if heading:
                lines.extend([f"## {heading}", ""])
            lines.append(text + " " + " ".join(f"[{sid}]" for sid in ids))
            lines.append("")
            cited.update(ids)
    else:
        lines.extend(["## Verified findings", ""])
        for index, item in enumerate(verified):
            if index == highlight_count and highlight_count:
                lines.extend(["", "### Other findings", ""])
            refs = ", ".join(f"[{sid}]" for sid in item["source_ids"])
            lines.append(f"- {item['claim']} {refs}")
    if not verified:
        lines.extend(
            [
                "",
                "## No verified findings",
                "",
                "No verified claims were confirmed from the collected sources.",
            ]
        )

    if data_results:
        lines.extend(["", "## Dataset statistics"])
        for ds in data_results.values():
            lines.extend(dataset_table(ds))

    if unsupported:
        lines.extend(["", "## Evidence limitations", ""])
        lines.append(f"- Claims without full source support were excluded ({len(unsupported)}).")

    sources = [src for src in state.get("sources", []) if src.get("source_id") in cited]
    if brief.get("contract"):
        included = set(extract_inline_citations("\n".join(lines)))
        sources = [s for s in sources if s["source_id"] in included]
    if sources or not brief.get("contract"):
        lines.extend(["", "## References", *_format_references(sources)])
    return "\n".join(lines)


def report_warnings(state: ResearchState):
    events = state.get("agent_execution_results") or []
    failures = {e["agent"] for e in events if e.get("status") == "failed"}
    failures.update(e["agent"] for e in state.get("errors", []))
    warnings = [
        f"{e['agent']} — {e.get('reason') or 'Execution was limited.'}"
        for e in events
        if e.get("status") == "degraded"
    ]
    if failures:
        warnings.append(f"Failed agents include {', '.join(sorted(failures))}.")
    if state.get("unsupported_claims") or state.get("contradictions"):
        warnings.append("Some claims or contradictions remain unresolved.")
    if state.get("stop_reason"):
        warnings.append(state["stop_reason"])
    elif state.get("current_route") == "needs_more_research":
        warnings.append("Verification found insufficient evidence.")
    return warnings, failures


def cited_highlights(draft: str, verified: list[dict]) -> list[dict]:
    """Resolve each selection against one verified claim. Never publish model prose."""
    selected = []
    for line in draft.splitlines():
        line = line.strip().removeprefix("- ")
        start = 0
        for group in re.finditer(r"(?:\[[\w.:-]+\][, \t]*)+", line):
            phrase = line[start : group.start()].strip().removesuffix(".")
            if start:
                phrase = phrase.removeprefix("and ")
            ids = set(extract_inline_citations(group[0]))
            matches = []
            for claim in verified:
                if not ids or not ids.issubset(claim["source_ids"]):
                    continue
                text = " ".join(claim["claim"].split()).removesuffix(".")
                # A short label can select a unique non-numeric finding. Render it in full.
                label = not re.search(r"\d", text) and text.casefold().startswith(
                    phrase.casefold() + " "
                )
                if text == phrase or label:
                    matches.append(claim)
            if len(matches) != 1:
                return []
            if matches[0] not in selected:
                selected.append(matches[0])
            start = group.end()
        if line[start:].strip(" ."):
            return []
    return selected


def choose_highlights(state: ResearchState, llm):
    """Let the model prioritize evidence. The application supplies the wording and citations."""
    verified = state["verified_claims"][:20]
    draft, event = invoke_agent_llm(
        "report",
        "User Query: {query}\nVerified findings: {verified}",
        {
            "query": state.get("user_query", ""),
            "verified": json.dumps(
                [
                    {"claim": " ".join(c["claim"].split()), "source_ids": c["source_ids"]}
                    for c in verified
                ]
            ),
        },
        tier="primary",
        temperature=0.2,
        fallback="Used the deterministic report template.",
        llm=llm,
    )
    if not draft:
        return [], event

    refs = set(extract_inline_citations(draft))
    allowed = {s["source_id"] for s in state.get("sources", [])}
    if not refs or not refs <= allowed or comparison_gap(state, refs):
        problem = "Missing or invalid citations."
    else:
        selected = cited_highlights(draft, verified)
        if selected:
            return selected, event
        problem = "A reported number or statement did not match its own citation."
    event.update(status="degraded", reason=f"{problem} Used the deterministic report template.")
    return [], event


def group_findings(state):
    """Keep each document or named alternative visible even when the model is offline."""
    sources = {s["source_id"]: s for s in state["sources"]}
    names = [
        name
        for name in state["structured_query"].get("entities", [])
        if name and name in state["user_query"] and re.fullmatch(r"[\w +.-]+", name)
    ]
    groups = {}
    for fact in state["verified_claims"]:
        source = sources.get(fact["source_ids"][0], {})
        if source.get("type") == "document":
            label = Path(source.get("file_path") or "Document").name
        else:
            text = fact["claim"].casefold()
            label = next((name for name in names if name.casefold() in text), "Other evidence")
        groups.setdefault(label, []).append(fact)
    return groups


def explain_findings(state, llm):
    """Reuse the article review step before publishing a comparison or method explanation."""
    brief = state.get("structured_query", {})
    facts = dict(enumerate(state["verified_claims"][: 32 if brief.get("criteria") else 16], 1))
    sections = SECTIONS.get(brief.get("contract"), "Explanation")
    if brief.get("criteria") or brief.get("contract") == "overview":
        sections = ", ".join(brief.get("objectives", [])) + (
            ". Explain each supported point once. Distinguish the documents and "
            "explicitly discuss shared and different methods when comparing."
        )
    labels = {s["source_id"]: s.get("title", "") for s in state.get("sources", [])}
    draft, event = invoke_agent_llm(
        "synthesis",
        "Question: {query}\nRequested sections: {sections}\nNumbered findings: {facts}",
        {
            "query": state["user_query"],
            "sections": sections,
            "facts": json.dumps(
                {
                    n: (labels.get(f["source_ids"][0], "") + " — " if brief.get("criteria") else "")
                    + f["claim"]
                    for n, f in facts.items()
                }
            ),
        },
        tier="primary",
        temperature=0,
        schema=Article,
        llm=llm,
        fallback="Used cited findings.",
    )
    event["agent"] = "report"
    if not draft:
        return [], event
    brief = state.get("structured_query", {})
    paragraphs, review = checked_paragraphs(
        draft, facts, llm, allow_paraphrase=bool(brief.get("contract"))
    )
    cited = {sid for _, _, ids in paragraphs for sid in ids}
    prose = " ".join(text for _, text, _ in paragraphs)
    evidence_text = " ".join(f["claim"] for f in facts.values()).lower()
    supported_alts = [opt for opt in brief.get("alternatives", []) if opt.lower() in evidence_text]
    missing_alts = [opt for opt in supported_alts if opt.lower() not in prose.lower()]
    missing_rec = len(supported_alts) >= 2 and not re.search(
        r"\b(if|when|where|depends)\b", prose, re.I
    )
    unique = {}
    for block in paragraphs:
        unique.setdefault(block[1].casefold(), block)
    paragraphs = list(unique.values())
    if not paragraphs or (not brief.get("criteria") and comparison_gap(state, cited)):
        event.update(
            status="degraded", reason="Could not verify the synthesis. Used cited findings."
        )
        return [], event
    notes = []
    if len(paragraphs) != len(draft.paragraphs):
        notes.append("Omitted paragraphs without full support.")
    if missing_alts:
        notes.append(f"Synthesis omitted supported option(s): {', '.join(missing_alts)}.")
    if missing_rec:
        notes.append("Synthesis omitted a conditional recommendation.")
    if notes:
        event.update(status="degraded", reason=" ".join(notes))
    elif review.get("status") == "degraded":
        event.update(status="degraded", reason=review["reason"])
    return paragraphs, event


def distinct_overview(facts):
    """Keep the most informative version of repeated definitions in the reader."""
    seen = set()
    kept = []
    for fact in facts:
        line = fact["claim"].casefold()
        predicate = re.search(r"\b(?:is|serves as) (?:the|an?) (.+?)(?:[.,;]|$)", line)
        key = predicate[1] if predicate else line
        if key not in seen:
            kept.append(fact)
            seen.add(key)
    return kept


def write_report(
    state: ResearchState,
    *,
    llm: Any = None,
    export_formats: list[str] | None = None,
    export_dir: str | Path | None = None,
) -> ResearchState:
    """Generate the final Markdown report and optional PDF/DOCX export artifacts."""
    verified = state.get("verified_claims") or []
    warnings, failures = report_warnings(state)
    query = state.get("structured_query", {})
    highlights = []
    paragraphs = []
    event = {"agent": "report", "status": "completed"}
    kind = query.get("contract")
    topic = query.get("article_topic")
    verification = next(
        (
            e
            for e in reversed(state.get("agent_execution_results", []))
            if e.get("agent") == "verification"
        ),
        {},
    )
    if kind == "dataset":
        verified = sorted(verified, key=lambda f: "has 0 missing" in f["claim"])
    if kind == "overview" and not topic:
        verified = sorted(
            verified,
            key=lambda f: (
                not re.search(TOPICS["overview"], f["claim"], re.I),
                not f["claim"].lower().removeprefix("the ").startswith(query["subject"].lower()),
                len(f["claim"]),
            ),
        )
        state = {**state, "verified_claims": distinct_overview(verified)}
    if topic and not verified:
        markdown_report = (
            f"# {topic}\n\nNo article was generated. The search did not return enough "
            "readable evidence about this topic. Try a more specific subject or attach "
            "a relevant document in Files only."
        )
        warnings.append("No topic-specific findings could be verified.")
    elif topic:
        lines, cited, event = write_article(state, llm)
        if query.get("timeline"):
            # The Answer tab shows three findings before the user expands the rest.
            highlights = timeline_findings(verified, 3, topic)
        if event["status"] == "degraded":
            warnings.append(event["reason"])
        if state.get("verification_gap"):
            lines.extend(["## Coverage", "", state["verification_gap"], ""])
        for conflict in state.get("contradictions", []):
            lines.extend([f"**Unresolved disagreement** · {conflict['description']}", ""])
            cited.update(conflict["conflicting_source_ids"])
        # Let the first citation in the article appear as [1] in the reader.
        by_id = {s["source_id"]: s for s in state["sources"]}
        order = extract_inline_citations("\n".join(lines))
        sources = [by_id[sid] for sid in order if sid in cited and sid in by_id]
        lines.extend(["## References", *_format_references(sources)])
        markdown_report = "\n".join(lines)
    elif state.get("comparison_gap"):
        warnings.append(state["comparison_gap"])
    elif not verified:
        warnings.append("No verified findings are available. No synthesis was attempted.")
    elif kind:
        exact = (
            kind == "dataset"
            or query.get("local_statistic")
            or (
                kind == "document"
                and (state.get("comparison_notes") or state.get("contradictions"))
            )
        )
        if (
            not exact
            and not verification.get("extractive_only")
            and len(verified) >= 2
            and kind != "factcheck"
            and not state.get("contradictions")
        ):
            paragraphs, event = explain_findings(state, llm)
            if paragraphs:
                missing = missing_coverage(
                    query, [{"claim": text, "source_ids": ids} for _, text, ids in paragraphs]
                )
                omitted = set(missing) - set(missing_coverage(query, verified))
                if omitted:
                    for objective in sorted(omitted):
                        pattern = TOPICS.get(objective, re.escape(objective))
                        fact = next(
                            (f for f in verified if re.search(pattern, f["claim"], re.I)), None
                        )
                        if fact and not any(fact["claim"] == text for _, text, _ in paragraphs):
                            paragraphs.append(
                                (f"Source excerpt · {objective}", fact["claim"], fact["source_ids"])
                            )
                    note = "The draft omitted supported objectives. Retained cited excerpts."
                    event.update(
                        status="degraded", reason=(event.get("reason", "") + " " + note).strip()
                    )
        if kind=="dataset" and state.get("research_mode") and not (query.get("operations") or query.get("local_statistic")):
            # The interactive report can show the calculation even without an AI interpretation.
            settings = current_settings()
            if all(
                _is_placeholder_secret(token)
                for token in (settings.groq_api_key, settings.huggingfacehub_api_token)
            ):
                event.update(
                    status="degraded", reason="LLM unavailable. Showing computed results only."
                )
        if not exact and not paragraphs and kind != "factcheck":
            warnings.append("Full synthesis unavailable. The report presents source evidence.")
        if kind == "factcheck" and "Insufficient evidence" in direct_answer(state, []):
            warnings.append("The evidence does not settle the claim.")
        if event["status"] == "degraded":
            warnings.append(event["reason"])
    elif (
        len(verified) >= 2
        and not (state.get("comparison_notes") or state.get("contradictions"))
        and (
            query.get("local_methods")
            or (query.get("intent") == "comparison" and not state.get("uploaded_documents"))
        )
    ):
        paragraphs, event = explain_findings(state, llm)
        groups = group_findings(state)
        highlights = [items[0] for items in groups.values()][:3]
        if not paragraphs:
            # Keep quotes and source IDs together. Do not invent a recommendation.
            for label, items in groups.items():
                for index, item in enumerate(items[:3]):
                    heading = f"Source excerpts · {label}" if index == 0 else ""
                    paragraphs.append((heading, f"“{item['claim']}”", item["source_ids"]))
        if event["status"] == "degraded":
            warnings.append(event["reason"])
    elif not query.get("local_statistic") and not (
        query.get("local_comparison") and len(verified) <= 3
    ):
        highlights, event = choose_highlights(state, llm)
        if event["status"] == "degraded":
            warnings.append(event["reason"])

    ordered = highlights + [claim for claim in verified if claim not in highlights]
    display = state["verified_claims"] if kind == "overview" and not topic else ordered
    if not topic:
        markdown_report = render_report(
            {**state, "verified_claims": display}, len(highlights), paragraphs
        )

    answer = direct_answer({**state, "verified_claims": display}, paragraphs)
    if kind and not topic and verified:
        body = markdown_report.split("## References")[0]
        available = {s["source_id"] for s in state.get("sources", [])}
        cited = {sid for f in ordered for sid in f["source_ids"]}
        used = set(extract_inline_citations(body + "\n" + answer))
        if not used or not used <= cited & available:
            warnings.append("Report withheld due to an unresolved citation.")
            markdown_report = answer = "No publishable answer. Check the original sources."
    if (
        kind
        and not topic
        and verified
        and not paragraphs
        and any("Full synthesis" in w for w in warnings)
    ):
        title, _, body = markdown_report.partition("\n")
        markdown_report = title + "\n\n*Source evidence · Full synthesis unavailable.*\n" + body

    rows = [dict(row) for row in state.get("objective_status", [])]
    for row in rows:
        if row["status"] != "pending":
            continue
        name = row["description"]
        if name == "visualization":
            delivered = any(p.get("charts") for p in state.get("data_analysis_results", []))
        elif name == "page citations":
            delivered = bool(re.search(r"\bp\. \d+", markdown_report))
        elif name == "comparison table":
            delivered = "| Criterion |" in markdown_report
        else:
            pattern = (
                r"\b(?:both|share\w*|similar\w*|common)\b"
                if name == "similarities"
                else r"\b(?:whereas|unlike|differ\w*|contrast\w*|while)\b"
            )
            delivered = any(
                len({s.get("file_path") for s in state["sources"] if s["source_id"] in ids and s.get("file_path")}) >= 2 and re.search(pattern, text, re.I) for _, text, ids in paragraphs
            )
        if delivered:
            row.update(status="delivered", action="")
        else:
            row.update(status="missing", missing="No supported " + name + " in the output.")
    gaps = [row["description"] for row in rows if row["status"] == "missing"]
    if gaps and (query.get("criteria") or query.get("operations")):
        note = "Incomplete requirements — " + ", ".join(gaps) + "."
        warnings.append(note)
        answer += "\n\n" + note
        markdown_report = markdown_report.replace(
            "\n## References",
            "\n## Incomplete requirements\n\n"
            + "\n".join(
                "- " + row["description"] + " · " + row["missing"]
                for row in rows
                if row["status"] == "missing"
            )
            + "\n\n## References",
            1,
        )
    reason = state.get("stop_reason", "")
    if gaps and (query.get("criteria") or query.get("operations")):
        reason = note
    elif verification.get("extractive_only"):
        reason = "Model review was empty. Exact source excerpts are available."
    elif verification.get("source_matching"):
        reason = "Source text matched the requested topics. Independent review was unavailable."
    elif state.get("current_route") == "sufficient":
        reason = "Verification found sufficient evidence."
    elif not reason and state.get("research_iteration", 0) >= state.get("max_iterations", 3):
        reason = "Reached the configured limit for extra research rounds."
    status: CompletionStatus = "completed"
    if warnings:
        status = "failed" if failures and not verified else "degraded"
        heading = "Research failed" if status == "failed" else "Degraded execution"
        details = "\n".join(f"- {msg}" for msg in dict.fromkeys(warnings))
        markdown_report = f"{markdown_report}\n\n## {heading}\n\n{details}"
        event["status"] = status
        event.setdefault("reason", heading)

    files = export_report_files(
        markdown_report,
        base_name=state.get("user_query", "research_report"),
        export_dir=export_dir,
        formats=[] if topic and not verified else export_formats or [],
    )
    event["synthesis"] = (
        "No supported findings"
        if not verified
        else "Computed results"
        if kind == "dataset"
        else "Reviewed article"
        if topic and "Source excerpts" not in markdown_report
        else "Reviewed prose with source excerpts"
        if paragraphs and any(heading.startswith("Source excerpt") for heading, _, _ in paragraphs)
        else "Reviewed prose"
        if paragraphs
        else "Source evidence only"
    )
    event["exported_formats"] = list(files)
    return {
        "verified_claims": ordered,
        "objective_status": rows,
        "current_route": "partial" if (query.get("criteria") or query.get("operations")) and (gaps or verification.get("source_matching")) else state.get("current_route","report"),
        "answer": answer,
        "final_answer": markdown_report,
        "stop_reason": reason,
        "report_artifacts": {fmt: str(path) for fmt, path in files.items()},
        "completion_status": status,
        "agent_execution_results": [event],
    }
