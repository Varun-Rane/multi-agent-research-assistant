"""Answer, evidence and diagnostics for the current research turn."""

from __future__ import annotations

import re
from functools import partial
from tempfile import TemporaryDirectory
from typing import Any, cast

import pandas as pd
import streamlit as st

from src.metrics import evaluate_research_run, extract_inline_citations
from src.state import ResearchState
from src.tools.dataset_queries import dataset_label
from src.tools.document_tools import export_report_files


def _download(report: str, extension: str) -> bytes:
    """Build just the requested file without sharing report paths between sessions."""
    if extension == "md":
        return report.encode("utf-8")
    with TemporaryDirectory() as folder:
        files = export_report_files(report, export_dir=folder, formats=[extension])
        return files[extension].read_bytes()


def _export_menu(report: str) -> None:
    with st.popover("Export", icon=":material/download:"):
        for label, extension, mime in (
            ("PDF", "pdf", "application/pdf"),
            (
                "Word",
                "docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ),
            ("Markdown", "md", "text/markdown"),
        ):
            st.download_button(
                label,
                data=partial(_download, report, extension),
                mime=mime,
                file_name=f"research_report.{extension}",
                width="stretch",
                on_click="ignore",
            )


def _show_statistic(claim: dict[str, Any], datasets: list[dict[str, Any]]) -> bool:
    """Highlight a value only if the exact verified statement cites its dataset."""
    for dataset in datasets:
        if [dataset.get("source_id")] != claim.get("source_ids"):
            continue
        name = dataset_label(dataset)
        for column, stats in (dataset.get("numeric_summary") or {}).items():
            for metric, value in stats.items():
                if claim["claim"] == f"The {metric} of {column} in {name} is {value}.":
                    st.metric(f"{metric.capitalize()} {column}", str(value))
                    count = dataset["row_count"]
                    rows = "1 row" if count == 1 else f"{count:,} rows"
                    if dataset.get("scope"):
                        rows = f"{count:,} of {dataset['total_rows']:,} rows"
                    st.caption(f":material/table_chart: {name} · {rows}")
                    return True
    return False


def trend_chart(profile):
    if series := profile.get("time_series"):
        frame = pd.DataFrame(series)
        for column in frame.columns[1:4]:
            st.caption(f"Mean {column} by recorded period")
            st.bar_chart(
                frame,
                x="period",
                y=column,
                sort=False,
                alt=f"Mean recorded {column} for each period in chronological order",
            )


def _charts(state):
    for profile in state.get("data_analysis_results", []):
        for key, chart in profile.get("charts", {}).items():
            if not any(
                profile["source_id"] in f["source_ids"] and profile["operations"][key] == f["claim"]
                for f in state.get("verified_claims", [])
            ):
                continue
            st.caption(chart["title"])
            st.bar_chart(
                pd.DataFrame(chart["rows"]), x="group", y="value", sort=False, alt=chart["title"]
            )


def _reader_answer(state):
    answer = state["answer"]
    sources = {s["source_id"]: s for s in state.get("sources", [])}
    order = extract_inline_citations(state.get("final_answer", "") + "\n" + answer)
    local = []
    for number, sid in enumerate((s for s in order if s in sources), 1):
        source = sources[sid]
        url = source.get("url") or ""
        if url.startswith(("https://", "http://")) and not re.search(r"[\s()<>]", url):
            link = f"[[{number}]]({url})"
        else:
            link = f"[{number}]"
            if f"[{sid}]" in answer:
                local.append(f"{number} · {source.get('title', sid)}")
        answer = answer.replace(f"[{sid}]", link)
    st.markdown(answer)
    if local:
        with st.popover("Citation key", icon=":material/bookmark:"):
            for label in local:
                st.text(label)
    _charts(state)


def _answer(state: dict[str, Any]) -> None:
    claims = state.get("verified_claims") or []
    if not claims:
        st.subheader("No verified findings", anchor=False)
        if state.get("sources") and not state.get("rag_evidence"):
            if state.get("web_evidence") or state.get("academic_evidence"):
                st.write("The available text did not yield a supported answer. See Run details.")
            else:
                st.write("Sources were discovered but no readable evidence was available.")
        elif state.get("rag_evidence") and not state.get("comparison_gap"):
            st.write("The retrieved passages did not support an answer to this question.")
        else:
            st.write("No usable evidence was collected. Check Run details for retrieval errors.")
        return

    titles = {s["source_id"]: s.get("title") or s["source_id"] for s in state.get("sources", [])}

    brief = state.get("structured_query", {})
    if state.get("answer") and not (
        state.get("contradictions")
        or state.get("comparison_notes")
        or (brief.get("contract") == "dataset" and not brief.get("operations"))
    ):
        _reader_answer(state)
        return
    if brief.get("contract") == "dataset":
        for profile in state.get("data_analysis_results", []):
            if not profile.get("scope"):
                trend_chart(profile)

    def show_claim(claim: dict[str, Any]) -> None:
        if _show_statistic(claim, state.get("data_analysis_results") or []):
            return
        st.write(claim["claim"])
        refs = [titles.get(sid, sid) for sid in claim.get("source_ids", [])]
        if refs:
            st.caption(":material/bookmark: " + " · ".join(refs))

    with st.container(border=True, gap="xsmall"):
        if state.get("contradictions"):
            st.badge("Conflicting evidence", icon=":material/warning:", color="orange")
        elif state.get("comparison_notes") and state.get("verification_gap"):
            st.badge("Comparison limited", icon=":material/info:", color="orange")
        else:
            st.badge("Supported by sources", icon=":material/check_circle:", color="green")
        for note in state.get("comparison_notes", [])[:3]:
            gap = state.get("verification_gap")
            if gap and note.startswith(gap):
                continue  # The warning below the findings already explains this gap.
            if len(claims) == 2:
                note = note.splitlines()[0]
            for sid, title in titles.items():
                note = note.replace(f"[{sid}]", f"({title})")
            st.info(note)
        for claim in claims[:3]:
            show_claim(claim)
        if len(claims) > 3:
            with st.expander(f"More findings ({len(claims) - 3})", on_change="rerun") as more:
                if more.open:
                    for claim in claims[3:]:
                        show_claim(claim)


def _sources(state: dict[str, Any]) -> None:
    cited = {sid for c in state.get("verified_claims", []) for sid in c.get("source_ids", [])}
    sources = state.get("sources") or []
    if not sources:
        st.write("No sources were collected for this question.")
        return
    for used, label in ((True, "Supporting sources"), (False, "Other sources reviewed")):
        group = [s for s in sources if (s.get("source_id") in cited) == used]
        if not group:
            continue
        st.subheader(label, anchor=False)
        for source in group:
            title = source.get("title") or source.get("source_id") or "Untitled"
            with st.expander(
                title,
                key=f"source_{source['source_id']}",
                icon=":material/bookmark:" if used else ":material/draft:",
                on_change="rerun",
            ) as source_panel:
                if not source_panel.open:
                    continue
                info = [str(source.get("type", "source")).capitalize(), source.get("source_id")]
                info.append(
                    source.get("access")
                    or ("document text" if source.get("type") == "document" else "")
                )
                if published := source.get("published") or source.get("year"):
                    info.append(str(published))
                info.append("Supports findings" if used else "No accepted finding")
                if source.get("page") is not None:
                    info.append(f"Page {source['page']}")
                st.caption(" · ".join(filter(None, info)))
                for claim in state.get("verified_claims", []):
                    if source.get("source_id") in claim.get("source_ids", []):
                        st.write(claim["claim"])
                for field in ("rag_evidence", "web_evidence", "academic_evidence"):
                    for item in state.get(field, []):
                        if item.get("source_id") == source.get("source_id"):
                            passage = (
                                item.get("excerpt") or item.get("content") or item.get("abstract")
                            )
                            if passage:
                                st.caption("Original passage")
                                st.text(passage)
                url = source.get("url") or ""
                if url.startswith(("https://", "http://")):
                    st.link_button("Open source", url, icon=":material/open_in_new:")
                metadata = {
                    key: value
                    for key, value in source.items()
                    if key not in {"file_path", "title", "source_id", "url", "page", "type"}
                }
                if metadata:
                    st.json(metadata, expanded=False)


def format_agent_status_rows(state: dict) -> list[dict]:
    fields = (
        "elapsed_ms",
        "task_id",
        "target_agent",
        "chunks_retrieved",
        "results_kept",
        "search_summary",
        "papers_found",
        "datasets_analyzed",
        "verified_count",
        "unsupported_count",
        "contradiction_count",
        "iteration",
        "reason",
        "error",
    )
    rows = []
    for event in state.get("agent_execution_results", []):
        details = [f"{key}={event[key]}" for key in fields if event.get(key) is not None]
        rows.append(
            {
                "Agent": event.get("agent", "unknown"),
                "Status": event.get("status", "unknown"),
                "Summary": ", ".join(details) or "Executed",
            }
        )
    return rows


def show_claim_details(state):
    for field, label in (
        ("unsupported_claims", "Unresolved claims"),
        ("verified_claims", "Verified claims"),
    ):
        items = state.get(field) or []
        if field == "verified_claims" and any(
            c.get("rationale") == "Exact source excerpt. No model decision." for c in items
        ):
            label = "Matched source excerpts"
        if items:
            with st.expander(f"{label} ({len(items)})", on_change="rerun") as panel:
                if panel.open:
                    for item in items:
                        st.write(item["claim"])
                        fields = [
                            "Excerpt"
                            if label == "Matched source excerpts"
                            else item.get("status", "").replace("_", " ").capitalize(),
                            item.get("rationale"),
                            ", ".join(item.get("source_ids", [])),
                        ]
                        st.caption(" · ".join(field for field in fields if field))


def _details(state: dict[str, Any]) -> None:
    score = evaluate_research_run(cast(ResearchState, state))
    events = state.get("agent_execution_results") or []
    checks = [e for e in events if e["agent"] == "verification"]
    last = checks[-1] if checks else {}
    matched = last.get("extractive_only") or last.get("source_matching")
    evaluated = last.get(
        "evaluated",
        bool(state.get("verified_claims"))
        or any(c.get("source_ids") for c in state.get("unsupported_claims", [])),
    )
    cited = score["valid_citations"] or score["dangling_citations"]
    cols = st.columns(4)
    grounding = (
        f"{score['grounding_score']:.0%}"
        if evaluated and not last.get("empty_review")
        else "Not evaluated"
    )
    cols[0].metric("Grounding", grounding)
    cols[1].metric(
        "Valid citations", f"{score['citation_precision']:.0%}" if cited else "Not evaluated"
    )
    cols[2].metric(
        "Matched excerpts" if matched else "Verified claims",
        score["verified_claims_count"],
    )
    cols[3].metric("Conflicts", score["contradictions_count"])
    st.caption(
        "Verification checks whether passages match the question and support each claim. "
        "The sources themselves can still be wrong."
    )
    st.caption(
        f"Refinements · {state.get('research_iteration', 0)} of {state.get('max_iterations', 0)}"
    )
    if rows := state.get("objective_status"):
        st.markdown("**Original request**")
        st.text(state["user_query"])
        done = sum(row["status"] in {"supported", "delivered"} for row in rows)
        st.markdown(f"**Requirement coverage · {done} of {len(rows)}**")
        st.caption(
            (
                "Evidence support and delivery are checked separately. Matching text "
                "alone does not establish a complete explanation."
            )
            if matched
            else (
                "Grounding measures support for returned claims. Coverage checks the "
                "original request."
            )
        )
        st.dataframe(
            [
                {
                    "Requirement": r["description"],
                    "Status": r["status"],
                    "Evidence": len(r["evidence_ids"]),
                    "Missing": r["missing"],
                    "Next action": r["action"],
                    "Tasks": ", ".join(r["task_ids"]),
                }
                for r in rows
            ],
            hide_index=True,
            alt="Evidence and missing information by requirement",
        )
        if last.get("review_gap"):
            st.text(last["review_gap"])
    elif objectives := state.get("structured_query", {}).get("objectives"):
        st.write("Research objectives · " + " · ".join(objectives))
    if not evaluated:
        st.info(
            "No claims were evaluated."
            if not last.get("eligible")
            else "No decisions were returned for the eligible passages."
        )
    if "extracted" in last:
        st.markdown("**Evidence by round**")
        for number, check in enumerate(checks, 1):
            if "extracted" not in check:
                continue
            st.write(
                f"Round {number} · {check['sources_found']} sources discovered · "
                f"{check['sources_read']} read · {check['extracted']} passages extracted · "
                f"{check['relevant']} relevant · {check['generated']} candidate claims"
            )
            if "eligible" in check:
                st.caption(
                    f"{check['eligible']} eligible for model review · "
                    f"{check.get('model_decisions', 0)} model decisions"
                )
            label = (
                "matched excerpts"
                if check.get("extractive_only") or check.get("source_matching")
                else "verified"
            )
            st.caption(
                f"{check['evaluated']} checked · {check['verified_count']} {label} · "
                f"{check['unsupported_count']} unresolved"
            )
        for field in () if state.get("objective_status") else ("covered", "uncovered"):
            if last.get(field):
                st.write(field.capitalize() + " objectives · " + ", ".join(last[field]))
    for event in events:
        if event.get("synthesis"):
            st.write("Synthesis · " + event["synthesis"])
    if reason := state.get("stop_reason"):
        st.write(reason)
    if gap := state.get("verification_gap"):
        st.caption("Verifier’s assessment")
        st.text(gap)
    for conflict in state.get("contradictions") or []:
        st.warning(f"{conflict.get('topic', 'Conflict')} · {conflict.get('description', '')}")
    for error in state.get("errors") or []:
        st.error(f"{error.get('agent', 'Unknown agent')} · {error.get('message', 'Failed')}")

    reasons = dict.fromkeys(
        f"{event['agent'].replace('_', ' ').capitalize()} — {event['reason']}"
        for event in events
        if event.get("status") in {"degraded", "failed"}
        and event.get("reason")
        and event["reason"] != "Degraded execution"
    )
    if reasons:
        st.subheader("Limitations", anchor=False)
        for reason in reasons:
            st.write(reason)

    show_claim_details(state)
    if events:
        with st.expander("Agent activity", on_change="rerun") as activity:
            if activity.open:
                st.dataframe(
                    format_agent_status_rows(state),
                    hide_index=True,
                    alt="Agent outcomes and reasons for fallback",
                )
    if plan := state.get("research_plan"):
        with st.expander("Research plan", on_change="rerun") as tasks:
            if tasks.open:
                rows = [
                    {
                        "Round": task.get("round", 0) + 1,
                        "Status": task.get("status", "pending"),
                        "Specialist": task.get("agent"),
                        "Task": task.get("description"),
                        "ID": task.get("task_id"),
                        "Depends on": ", ".join(task.get("dependencies") or []),
                        "Notes": task.get("reason", ""),
                    }
                    for task in plan
                ]
                st.dataframe(rows, hide_index=True, alt="Task outcomes, dependencies and failures")


def _notice(state: dict[str, Any]) -> None:
    """Summarize limitations without hiding failures behind a successful result."""
    outcome = state.get("completion_status")
    if outcome == "failed":
        st.error("Research failed. See Run details for the cause.")
    elif outcome == "degraded":
        reason = "Some steps used fallback methods or returned incomplete evidence."
        events = state.get("agent_execution_results") or []
        if state.get("contradictions"):
            reason = "Sources disagree on some findings."
        elif state.get("errors") or any(e.get("status") == "failed" for e in events):
            reason = "One or more research steps failed."
        elif any(e.get("empty_review") for e in events):
            reason = "The model returned no verification decisions in at least one round."
        elif any(e.get("error_type") == "ModelUnavailableError" for e in events):
            reason = "Groq could not find a configured model. Check the model IDs in .env."
        elif any("LLM unavailable" in str(e.get("reason")) for e in events):
            reason = "The AI model was unavailable for some steps."
        gap = state.get("verification_gap")
        if gap and any(note.startswith(gap) for note in state.get("comparison_notes", [])):
            reason = gap
        if state.get("comparison_gap"):
            reason = state["comparison_gap"]
        if state.get("structured_query", {}).get("article_topic"):
            if not state.get("verified_claims"):
                reason = "The search found no usable passages about the requested subject."
            elif gap and state["structured_query"].get("timeline"):
                reason = gap
            elif any("Used cited extracts" in e.get("reason", "") for e in events):
                reason = "Some text could not be verified. The report includes cited excerpts."
            elif any(
                "Paragraphs without full source support" in e.get("reason", "") for e in events
            ):
                reason = "Some paragraphs were omitted because their sources did not support them."
            elif gap:
                reason = gap
        for event in events:
            if event.get("question_issue"):
                reason = event["question_issue"]
        st.warning(f"Research finished with limitations. {reason} See Run details.")


def reader_citations(report: str) -> str:
    """Number the references in bibliography order, including in older saved reports."""
    _, _, references = report.rpartition("\n## References\n")
    ids = re.findall(r"^- \*\*\[([\w.:-]+)\]\*\* ", references, re.MULTILINE)
    numbers = {sid: f"[{i}]" for i, sid in enumerate(dict.fromkeys(ids), 1)}
    # Older document titles repeated the page after the file name.
    report = re.sub(r"\(p\. (\d+)\) · Page \1$", r"(p. \1)", report, flags=re.MULTILINE)
    return re.sub(r"\[([\w.:-]+)\]", lambda m: numbers.get(m[1], m[0]), report)


def show_results(final_state: dict[str, Any]) -> None:
    """Render the answer immediately. Only build the selected supporting view."""
    query = final_state.get("user_query", "")
    report = final_state.get("final_answer") or ""
    outcome = final_state.get("completion_status")
    topic = final_state.get("structured_query", {}).get("article_topic")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.header(topic or query or "Research results", anchor=False)
        if query and (outcome in {"failed", "degraded"} or final_state.get("errors")):
            if st.button(
                "Retry", icon=":material/refresh:", key="retry_failed_run", type="tertiary"
            ):
                st.session_state["retry_query"] = query
                st.rerun()
        if report and outcome != "failed" and (not topic or final_state.get("verified_claims")):
            _export_menu(report)

    sources = final_state.get("sources") or []
    answer, full, evidence, details = st.tabs(
        ["Answer", "Report", f"Sources ({len(sources)})", "Run details"],
        key="result_view",
        on_change="rerun",
    )
    if answer.open:
        with answer:
            if outcome != "failed":
                _answer(final_state)
            _notice(final_state)
    elif evidence.open:
        with evidence:
            _notice(final_state)
            _sources(final_state)
    elif full.open:
        with full:
            _notice(final_state)
            # The page already has a title and a status. Keep both in the download.
            body = report.removeprefix(f"# Research Report: {query}\n\n")
            if outcome in {"degraded", "failed"}:
                heading = "Degraded execution" if outcome == "degraded" else "Research failed"
                body = body.rsplit(f"\n\n## {heading}\n\n", 1)[0]
            if topic:
                body = body.removeprefix(f"# {topic}\n\n")
                # The warning above the report already explains this gap. Retain it in exports.
                gap = final_state.get("verification_gap")
                if (
                    gap
                    and outcome == "degraded"
                    and final_state["structured_query"].get("timeline")
                ):
                    body = body.replace(f"## Coverage\n\n{gap}\n\n", "", 1)
            st.markdown(reader_citations(body) or "No report generated.")
            _charts(final_state)
    elif details.open:
        with details:
            _details(final_state)
