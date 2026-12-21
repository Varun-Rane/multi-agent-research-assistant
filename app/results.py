"""Answer, evidence and diagnostics for the current research turn."""

from __future__ import annotations

from functools import partial
from tempfile import TemporaryDirectory
from typing import Any, cast

import streamlit as st

from src.metrics import evaluate_research_run
from src.state import ResearchState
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
        name = dataset.get("file_name", "Dataset")
        for column, stats in (dataset.get("numeric_summary") or {}).items():
            for metric, value in stats.items():
                if claim["claim"] == f"The {metric} of {column} in {name} is {value}.":
                    st.metric(f"{metric.capitalize()} {column}", str(value))
                    count = dataset["row_count"]
                    rows = "1 row" if count == 1 else f"{count:,} rows"
                    st.caption(f":material/table_chart: {name} · {rows}")
                    return True
    return False


def _answer(state: dict[str, Any]) -> None:
    claims = state.get("verified_claims") or []
    if not claims:
        st.subheader("No verified findings", anchor=False)
        st.write("Try a more specific question or attach a source that covers the topic.")
        return

    titles = {s["source_id"]: s.get("title") or s["source_id"] for s in state.get("sources", [])}

    def show_claim(claim: dict[str, Any]) -> None:
        if _show_statistic(claim, state.get("data_analysis_results") or []):
            return
        st.write(claim["claim"])
        refs = [titles.get(sid, sid) for sid in claim.get("source_ids", [])]
        if refs:
            st.caption(":material/bookmark: " + " · ".join(refs))

    with st.container(border=True, gap="xsmall"):
        st.badge("Supported by sources", icon=":material/check_circle:", color="green")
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
                if source.get("page") is not None:
                    info.append(f"Page {source['page']}")
                st.caption(" · ".join(filter(None, info)))
                for claim in state.get("verified_claims", []):
                    if source.get("source_id") in claim.get("source_ids", []):
                        st.write(claim["claim"])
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
        "task_id",
        "target_agent",
        "chunks_retrieved",
        "results_kept",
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
        if items:
            with st.expander(f"{label} ({len(items)})", on_change="rerun") as panel:
                if panel.open:
                    for item in items:
                        st.write(item["claim"])
                        fields = [
                            item.get("status", "").replace("_", " ").capitalize(),
                            item.get("rationale"),
                            ", ".join(item.get("source_ids", [])),
                        ]
                        st.caption(" · ".join(field for field in fields if field))


def _details(state: dict[str, Any]) -> None:
    score = evaluate_research_run(cast(ResearchState, state))
    cols = st.columns(4)
    cols[0].metric("Grounding", f"{score['grounding_score']:.0%}")
    cols[1].metric("Valid citations", f"{score['citation_precision']:.0%}")
    cols[2].metric("Verified claims", score["verified_claims_count"])
    cols[3].metric("Conflicts", score["contradictions_count"])
    st.caption(
        "Verification checks whether passages match the question and support each claim. "
        "The sources themselves can still be wrong."
    )
    if reason := state.get("stop_reason"):
        st.write(reason)
    if gap := state.get("verification_gap"):
        st.caption("Verifier’s assessment")
        st.text(gap)
    for conflict in state.get("contradictions") or []:
        st.warning(f"{conflict.get('topic', 'Conflict')} · {conflict.get('description', '')}")
    for error in state.get("errors") or []:
        st.error(f"{error.get('agent', 'Unknown agent')} · {error.get('message', 'Failed')}")

    events = state.get("agent_execution_results") or []
    reasons = dict.fromkeys(
        f"{event['agent'].replace('_', ' ').capitalize()} — {event['reason']}"
        for event in events
        if event.get("status") in {"degraded", "failed"} and event.get("reason")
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
        elif any(e.get("error_type") == "ModelUnavailableError" for e in events):
            reason = "Groq could not find a configured model. Check the model IDs in .env."
        elif any("LLM unavailable" in str(e.get("reason")) for e in events):
            reason = "The AI model was unavailable for some steps."
        if state.get("comparison_gap"):
            reason = state["comparison_gap"]
        st.warning(f"Research finished with limitations. {reason} See Run details.")


def show_results(final_state: dict[str, Any]) -> None:
    """Render the answer immediately. Only build the selected supporting view."""
    query = final_state.get("user_query", "")
    report = final_state.get("final_answer") or ""
    outcome = final_state.get("completion_status")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.header(query or "Research results", anchor=False)
        if query and (outcome in {"failed", "degraded"} or final_state.get("errors")):
            if st.button(
                "Retry", icon=":material/refresh:", key="retry_failed_run", type="tertiary"
            ):
                st.session_state["retry_query"] = query
                st.rerun()
        if report and outcome != "failed":
            _export_menu(report)

    sources = final_state.get("sources") or []
    answer, evidence, full, details = st.tabs(
        ["Answer", f"Sources ({len(sources)})", "Report", "Run details"],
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
            st.markdown(body or "No report generated.")
    elif details.open:
        with details:
            _details(final_state)
