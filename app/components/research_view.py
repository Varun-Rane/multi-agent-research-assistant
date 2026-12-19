"""Section 1: Autonomous Research Assistant chat and workflow inspector."""

from __future__ import annotations

from typing import Any

import streamlit as st
from langgraph.types import Command

from app.components.state_helpers import (
    build_mode_handlers,
    export_report_files,
    format_agent_status_rows,
    prepare_research_state,
    save_uploaded_bytes,
)
from src.evaluation.answer_evaluation import evaluate_research_run
from src.graph.workflow import build_workflow
from src.memory.checkpointer import get_sqlite_checkpointer, make_thread_config
from src.tools.document_tools import ALLOWED_UPLOAD_EXTENSIONS

_NODE_LABELS: dict[str, str] = {
    "query_understanding": "Analyzing query intent and scope",
    "clarification_gate": "Checking clarification status",
    "research_planner": "Creating structured research plan",
    "supervisor": "Dispatching specialized agents",
    "knowledge_agent": "Searching uploaded documents (RAG)",
    "web_research_agent": "Collecting web evidence",
    "academic_agent": "Querying arXiv & Semantic Scholar",
    "data_analysis_agent": "Profiling tabular datasets",
    "evidence_collector": "Normalizing & deduplicating sources",
    "verification_agent": "Verifying claims & checking contradictions",
    "critic_agent": "Running independent critical review",
    "report_agent": "Synthesizing final report",
}


def _execute_research_run(
    *,
    query: str | None = None,
    resume_value: str | None = None,
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Stream a LangGraph workflow execution with live Streamlit progress feedback."""
    saver = get_sqlite_checkpointer()
    handlers = build_mode_handlers(cfg["mode"])
    app = build_workflow(handlers=handlers, checkpointer=saver)
    thread_cfg = make_thread_config(cfg["thread_id"])

    if resume_value is not None:
        graph_input: Any = Command(resume=resume_value)
    else:
        uploaded = st.session_state.get("uploaded_docs_meta") or []
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in (st.session_state.get("chat_messages") or [])[-6:]
        ]
        graph_input = prepare_research_state(
            query or "",
            uploaded_documents=uploaded,
            conversation_history=history,
            mode_name=cfg["mode"],
            max_iterations=int(cfg["max_iterations"]),
            requires_human_approval=bool(cfg["enable_hitl"]),
        )

    progress = st.progress(0.0, text="Starting multi-agent workflow...")
    completed_steps = 0
    total_estimate = 8

    with st.status("Running Autonomous Research Workflow...", expanded=True) as status_box:
        for update in app.stream(graph_input, config=thread_cfg, stream_mode="updates"):
            for node_name in update:
                completed_steps += 1
                label = _NODE_LABELS.get(node_name, node_name)
                st.write(f"- Completed: **{label}**")
                progress.progress(
                    min(0.95, completed_steps / total_estimate),
                    text=label,
                )

        snapshot = app.get_state(thread_cfg)
        if snapshot.tasks and any(t.interrupts for t in snapshot.tasks):
            interrupt_payload = snapshot.tasks[0].interrupts[0].value
            st.session_state["pending_interrupt"] = interrupt_payload
            status_box.update(label="Clarification required to continue", state="running")
            progress.empty()
            return None

        status_box.update(label="Research workflow completed", state="complete")

    progress.progress(1.0, text="Complete")
    st.session_state["pending_interrupt"] = None
    final_state = dict(snapshot.values)
    st.session_state["last_research_state"] = final_state
    return final_state


def _render_results_inspector(final_state: dict[str, Any]) -> None:
    """Render report viewer, exports, agent status, verification scorecard, and sources."""
    tab_report, tab_plan, tab_verify, tab_sources, tab_errors = st.tabs(
        [
            "Final Report & Export",
            "Research Plan & Agents",
            "Evidence Verification",
            "Sources & Citations",
            "Errors & Diagnostics",
        ]
    )

    with tab_report:
        report_md = str(final_state.get("final_answer") or "")
        st.markdown(report_md or "_No report generated._")

        if report_md:
            st.divider()
            st.subheader("Export Report")
            if st.button("Prepare Markdown, PDF & DOCX Downloads", key="prep_exports"):
                files = export_report_files(
                    report_md,
                    base_name=str(final_state.get("user_query") or "research_report"),
                )
                st.session_state["prepared_exports"] = {
                    k: str(v) for k, v in files.items()
                }

            prepared = st.session_state.get("prepared_exports") or {}
            if prepared:
                c1, c2, c3 = st.columns(3)
                for col, fmt, mime in (
                    (c1, "md", "text/markdown"),
                    (c2, "pdf", "application/pdf"),
                    (
                        c3,
                        "docx",
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    ),
                ):
                    path_str = prepared.get(fmt)
                    if path_str:
                        with open(path_str, "rb") as fh:
                            col.download_button(
                                label=f"Download .{fmt.upper()}",
                                data=fh.read(),
                                file_name=f"research_report.{fmt}",
                                mime=mime,
                                use_container_width=True,
                            )

    with tab_plan:
        st.subheader("Structured Research Plan")
        plan = final_state.get("research_plan") or []
        if plan:
            st.dataframe(plan, use_container_width=True)
        else:
            st.info("No structured tasks recorded.")

        st.subheader("Agent Execution Status")
        status_rows = format_agent_status_rows(final_state)
        if status_rows:
            st.dataframe(status_rows, use_container_width=True)
        else:
            st.info("No execution events recorded.")

    with tab_verify:
        st.caption(
            "Note: Automated evidence verification is a heuristic source-matching "
            "assessment and not a mathematical proof of truth."
        )
        scorecard = evaluate_research_run(final_state)  # type: ignore[arg-type]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Grounding Score", f"{scorecard['grounding_score']:.0%}")
        m2.metric("Citation Precision", f"{scorecard['citation_precision']:.0%}")
        m3.metric("Verified Claims", scorecard["verified_claims_count"])
        m4.metric("Contradictions", scorecard["contradictions_count"])

        verified = final_state.get("verified_claims") or []
        unsupported = final_state.get("unsupported_claims") or []
        contradictions = final_state.get("contradictions") or []

        if verified:
            st.success(f"Verified / Partially Supported Claims ({len(verified)})")
            for claim in verified:
                st.markdown(
                    f"- **{claim.get('status', 'verified')}**: {claim.get('claim', '')} "
                    f"`{claim.get('source_ids', [])}`"
                )
        if unsupported:
            st.warning(f"Unsupported Claims ({len(unsupported)})")
            for claim in unsupported:
                st.markdown(f"- {claim.get('claim', '')} — _{claim.get('rationale', '')}_")
        if contradictions:
            st.error(f"Detected Contradictions ({len(contradictions)})")
            for item in contradictions:
                st.markdown(f"- **{item.get('topic', 'Conflict')}**: {item.get('description', '')}")

    with tab_sources:
        sources = final_state.get("sources") or []
        if not sources:
            st.info("No sources collected.")
        else:
            for src in sources:
                sid = src.get("source_id", "unknown")
                title = src.get("title", "Untitled")
                stype = src.get("type", "source")
                with st.expander(f"[{sid}] ({stype}) {title}"):
                    st.json(src)

    with tab_errors:
        errors = final_state.get("errors") or []
        if errors:
            for err in errors:
                st.error(
                    f"Agent `{err.get('agent', 'unknown')}` "
                    f"({err.get('error_type', 'Error')}): {err.get('message', '')}"
                )
            if st.button("Retry Last Research Query", key="retry_failed_run"):
                last_q = str(final_state.get("user_query") or "")
                if last_q:
                    st.session_state["retry_query"] = last_q
                    st.rerun()
        else:
            st.success("Zero runtime errors captured during this run.")


def render_research_assistant(cfg: dict[str, Any]) -> None:
    """Render the primary Research Assistant chat and orchestration workspace."""
    st.header("Autonomous Research Assistant")
    st.caption(
        "Submit a research question, optionally attach PDF/TXT/CSV/Excel files, "
        "and inspect verified evidence with citations."
    )

    with st.expander("Attach Documents or Datasets (Optional)", expanded=False):
        exts = [e.lstrip(".") for e in sorted(ALLOWED_UPLOAD_EXTENSIONS)]
        files = st.file_uploader(
            "Upload PDF, TXT, MD, CSV, or Excel files",
            type=exts,
            accept_multiple_files=True,
            key="assistant_uploader",
        )
        if files:
            saved_meta: list[dict[str, Any]] = []
            for f in files:
                try:
                    meta = save_uploaded_bytes(f.name, f.getvalue())
                    saved_meta.append(meta)
                except Exception as exc:
                    st.error(f"Rejected '{f.name}': {exc}")
            st.session_state["uploaded_docs_meta"] = saved_meta
            if saved_meta:
                st.success(f"Ready: {', '.join(m['file_name'] for m in saved_meta)}")

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    pending_interrupt = st.session_state.get("pending_interrupt")
    if pending_interrupt:
        st.warning("Clarification requested before planning:")
        for q in pending_interrupt.get("questions") or []:
            st.markdown(f"- {q}")
        clarification = st.text_input("Provide clarification", key="hitl_clarification_input")
        if st.button("Resume Research", type="primary"):
            result = _execute_research_run(resume_value=clarification, cfg=cfg)
            if result:
                st.session_state["chat_messages"].append(
                    {"role": "assistant", "content": result.get("final_answer", "")}
                )
                st.rerun()

    retry_query = st.session_state.pop("retry_query", None)
    prompt = st.chat_input("Ask a complex research question...")
    active_query = retry_query or prompt

    if active_query:
        st.session_state["prepared_exports"] = None
        if not retry_query:
            st.session_state["chat_messages"].append({"role": "user", "content": active_query})
            with st.chat_message("user"):
                st.markdown(active_query)

        with st.chat_message("assistant"):
            try:
                final_state = _execute_research_run(query=active_query, cfg=cfg)
                if final_state:
                    answer = str(final_state.get("final_answer") or "")
                    st.markdown(answer)
                    st.session_state["chat_messages"].append(
                        {"role": "assistant", "content": answer}
                    )
            except Exception as exc:
                st.error(f"Workflow execution failed: {exc}")

    last_state = st.session_state.get("last_research_state")
    if last_state:
        st.divider()
        _render_results_inspector(last_state)
