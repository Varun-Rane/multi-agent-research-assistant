"""Section 1: Autonomous Research Assistant chat and workflow inspector."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any

import streamlit as st
from langgraph.types import Command

from app.components.results import _render_results_inspector
from app.components.state_helpers import (
    RESEARCH_MODES,
    build_mode_handlers,
    prepare_research_state,
    save_uploaded_bytes,
)
from src.graph.workflow import build_workflow
from src.memory.checkpointer import get_sqlite_checkpointer, make_thread_config
from src.tools.document_tools import ALLOWED_UPLOAD_EXTENSIONS

_NODE_LABELS: dict[str, str] = {
    "start_research": "Starting a new evidence collection",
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
    handlers = build_mode_handlers(cfg["mode"])
    thread_cfg = make_thread_config(cfg["thread_id"])

    if resume_value is not None:
        graph_input: Any = Command(resume=resume_value)
    else:
        uploaded = st.session_state.get("uploaded_docs_meta") or []
        messages = st.session_state.get("chat_messages") or []
        if messages and messages[-1] == {"role": "user", "content": query}:
            messages = messages[:-1]
        history = [{"role": m["role"], "content": m["content"]} for m in messages[-6:]]
        graph_input = prepare_research_state(
            query or "",
            uploaded_documents=uploaded,
            conversation_history=history,
            mode_name=cfg["mode"],
            max_iterations=int(cfg["max_iterations"]),
            requires_human_approval=bool(cfg["enable_hitl"]),
        )

    saver = get_sqlite_checkpointer()
    with closing(saver.conn), st.status("Starting research…", type="compact") as status_box:
        app = build_workflow(handlers=handlers, checkpointer=saver)
        for update in app.stream(graph_input, config=thread_cfg, stream_mode="updates"):
            for node_name in update:
                if node_name == "__interrupt__":
                    continue
                label = _NODE_LABELS.get(node_name, node_name)
                status_box.update(label=label)
                st.caption(label)

        snapshot = app.get_state(thread_cfg)
        pause = next((i for task in snapshot.tasks for i in task.interrupts), None)
        if pause:
            st.session_state["pending_interrupt"] = pause.value
            status_box.update(label="Clarification required to continue", state="running")
            return None

        outcome = snapshot.values.get("completion_status")
        if outcome == "failed":
            status_box.update(label="Research failed", state="error")
        elif outcome == "degraded":
            status_box.update(label="Research finished with limitations", state="complete")
        else:
            status_box.update(label="Research workflow completed", state="complete")

    st.session_state["pending_interrupt"] = None
    final_state = dict(snapshot.values)
    st.session_state["last_research_state"] = final_state
    return final_state


def _set_question(question: str) -> None:
    st.session_state["research_question"] = question


def _welcome() -> None:
    st.space("large")
    with st.container(horizontal_alignment="center", gap="xxsmall"):
        st.image(str(Path(__file__).parent.parent / "assets" / "desk.svg"), width=194, alt="")
        st.title("What would you like to research?", anchor=False, text_alignment="center")
        st.markdown(
            "Ask a question about your files, the web or academic papers.",
            text_alignment="center",
        )
    st.space("xsmall")


def _examples(mode: str) -> None:
    prompts = (
        (
            "Compare methods",
            "compare_arrows",
            "How do keyword and vector search compare for document retrieval?",
        ),
        (
            "Find papers",
            "school",
            "Which recent papers evaluate factual accuracy in AI research assistants?",
        ),
        ("Analyze a dataset", "bar_chart", "How many rows and columns are in my uploaded dataset?"),
    )
    if mode == "Document & Data Focused":
        prompts = (
            (
                "Summarize a file",
                "description",
                "What are the main findings in my uploaded document?",
            ),
            ("Compare files", "difference", "Where do the uploaded documents agree or disagree?"),
            prompts[2],
        )
    elif mode == "Web + Academic Only":
        prompts = prompts[:2]
    with st.container(horizontal=True, horizontal_alignment="center", gap="small"):
        for label, icon, prompt in prompts:
            st.button(
                label,
                icon=f":material/{icon}:",
                key=f"example_{icon}",
                on_click=_set_question,
                args=(prompt,),
            )


def _change_mode() -> None:
    mode = st.session_state["research_mode"]
    st.session_state["max_iterations"] = RESEARCH_MODES[mode]["default_max_iterations"]


def _update_uploads(key: str) -> None:
    """Save each file on upload instead of rewriting it when a result tab opens."""
    saved = []
    rejected = []
    for file in st.session_state.get(key) or []:
        try:
            saved.append(save_uploaded_bytes(file.name, file.getvalue()))
        except (ValueError, OSError) as exc:
            rejected.append(f"{file.name} · {exc}")
    st.session_state["uploaded_docs_meta"] = saved
    st.session_state["upload_errors"] = rejected


def _composer(*, follow_up: bool, paused: bool) -> tuple[str | None, dict[str, Any]]:
    thread_id = st.session_state["thread_id"]
    with st.container(border=True, gap="xsmall"):
        prompt = st.chat_input(
            "Ask a follow-up question" if follow_up else "Ask a research question",
            key="research_question",
            height=48 if follow_up else 72,
            submit_mode="disable",
            disabled=paused,
        )
        with st.container(horizontal=True, vertical_alignment="center", gap="xsmall"):
            key = f"assistant_uploader_{thread_id}"
            with st.popover("Attach", icon=":material/attach_file:", disabled=paused):
                files = st.file_uploader(
                    "Documents and datasets",
                    type=[e.lstrip(".") for e in sorted(ALLOWED_UPLOAD_EXTENSIONS)],
                    accept_multiple_files=True,
                    key=key,
                    on_change=_update_uploads,
                    args=(key,),
                )
            if not files:
                st.session_state["uploaded_docs_meta"] = []
                st.session_state["upload_errors"] = []
            mode = st.selectbox(
                "Research sources",
                list(RESEARCH_MODES),
                format_func=lambda value: RESEARCH_MODES[value]["label"],
                icon=":material/travel_explore:",
                key="research_mode",
                width=179,
                persist_state="session",
                label_visibility="collapsed",
                on_change=_change_mode,
                disabled=paused,
            )
            assert mode is not None
            with st.popover("Options", icon=":material/tune:", type="tertiary", disabled=paused):
                st.caption(RESEARCH_MODES[mode]["description"])
                passes = st.slider(
                    "Maximum verification passes",
                    1,
                    5,
                    value=int(RESEARCH_MODES[mode]["default_max_iterations"]),
                    key="max_iterations",
                    persist_state="session",
                )
                clarify = st.checkbox(
                    "Ask for clarification when needed",
                    key="enable_hitl",
                    persist_state="session",
                )

        for error in st.session_state.get("upload_errors", []):
            st.error(error)
        uploads = st.session_state.get("uploaded_docs_meta") or []
        if uploads:
            names = ", ".join(item["file_name"] for item in uploads)
            if mode == "Web + Academic Only":
                st.warning(f"Web & papers excludes your files. Change sources to use {names}.")
            else:
                st.caption(f":material/draft: {names}")
        elif mode == "Document & Data Focused":
            st.caption("Attach a file to search your own documents or data.")

    return prompt, {
        "mode": mode,
        "thread_id": thread_id,
        "max_iterations": passes,
        "enable_hitl": clarify,
    }


def _earlier_questions(messages: list[dict[str, str]]) -> None:
    if not messages:
        return
    with st.expander("Earlier questions", icon=":material/history:", on_change="rerun") as history:
        if history.open:
            for index, message in enumerate(messages):
                if message["role"] == "user":
                    st.markdown(f"**{message['content']}**")
                else:
                    with st.expander(
                        "View previous report", key=f"earlier_{index}", on_change="rerun"
                    ) as previous:
                        if previous.open:
                            st.markdown(message["content"])


def render_research_assistant() -> None:
    """Show only the latest answer and keep earlier reports accessible on demand."""
    messages = st.session_state["chat_messages"]
    last = st.session_state.get("last_research_state")
    pending = st.session_state.get("pending_interrupt")
    retry = st.session_state.pop("retry_query", None)
    error = st.session_state.get("run_error")
    clarification = None
    if st.session_state.pop("show_answer", False):
        st.session_state["result_view"] = "Answer"
    view = st.empty()
    prompt, cfg = _composer(follow_up=bool(last), paused=bool(pending))
    query = (retry or prompt or "").strip() or None
    with view.container():
        if not any((last, pending, error)) and not query:
            _welcome()
        elif pending:
            st.header("One more detail", anchor=False)
            for question in pending.get("questions") or []:
                st.write(question)
            with st.form("clarify"):
                reply = st.text_input("Your clarification", key="hitl_clarification_input")
                if st.form_submit_button(
                    "Continue research", icon=":material/play_arrow:", key="resume_research"
                ):
                    if reply.strip():
                        clarification = reply.strip()
                    else:
                        st.warning("Add a detail to continue.")
        elif error and not query:
            st.error(error)
            if messages:
                st.button(
                    "Try again",
                    icon=":material/refresh:",
                    on_click=_set_question,
                    args=(messages[-1]["content"],),
                )
        elif last and not query:
            _render_results_inspector(last)

    if not query and clarification is None:
        if not messages and not last:
            _examples(cfg["mode"])
        _earlier_questions(messages[:-2] if last else messages[:-1])
        return

    if query:
        st.session_state["prepared_exports"] = None
        st.session_state["last_research_state"] = None
        st.session_state.pop("run_error", None)
        if retry and messages and messages[-1]["role"] == "assistant":
            messages.pop()
        else:
            messages.append({"role": "user", "content": query})
    try:
        with view.container():
            st.header(query or messages[-1]["content"], anchor=False)
            result = _execute_research_run(query=query, resume_value=clarification, cfg=cfg)
    except Exception as exc:
        if pending:
            st.error(f"Research could not resume ({type(exc).__name__}).")
            return
        st.session_state["run_error"] = (
            f"Research failed ({type(exc).__name__}). Check your sources and try again."
        )
    else:
        if result:
            st.session_state["show_answer"] = True
            messages.append({"role": "assistant", "content": result.get("final_answer", "")})
    st.rerun()
