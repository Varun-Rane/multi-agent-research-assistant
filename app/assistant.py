"""Ask a question, run the graph, and display its latest answer."""

from contextlib import closing
from pathlib import Path

import streamlit as st
from langgraph.types import Command

from app.results import show_results
from src.memory import get_sqlite_checkpointer, make_thread_config
from src.state import create_initial_state
from src.tools.document_tools import ALLOWED_UPLOAD_EXTENSIONS, save_uploaded_bytes
from src.workflow import build_workflow

RESEARCH_MODES: dict[str, dict] = {
    "All sources": {
        "agents": None,
        "passes": 3,
        "description": "Uses your files, web search and academic papers.",
    },
    "Files only": {
        "agents": ["knowledge", "data_analysis"],
        "passes": 2,
        "description": "Searches only your attached documents and datasets.",
    },
    "Web & papers": {
        "agents": ["web", "academic"],
        "passes": 2,
        "description": "Searches the web, arXiv and Semantic Scholar.",
    },
    "Quick overview": {
        "agents": None,
        "passes": 1,
        "description": "Uses all sources with one verification pass by default.",
    },
}


def run_research(graph_input):
    """Stream node progress and keep the checkpoint open until the last update."""
    config = make_thread_config(st.session_state.thread_id)
    saver = get_sqlite_checkpointer()
    with closing(saver.conn), st.status("Starting research…", type="compact") as progress:
        graph = build_workflow(checkpointer=saver)
        for update in graph.stream(graph_input, config=config, stream_mode="updates"):
            for node in update:
                if node == "__interrupt__":
                    st.session_state.pending_interrupt = update[node][0].value
                    return
                label = node.replace("_", " ").capitalize()
                progress.update(label=label)
                st.caption(label)
        result = graph.get_state(config).values
    st.session_state.pending_interrupt = None
    st.session_state.last_research_state = result
    st.session_state.chat_messages.append({"role": "assistant", "content": result["final_answer"]})
    st.session_state.result_view = "Answer"


def _set_question(question: str) -> None:
    st.session_state["research_question"] = question


def _welcome() -> None:
    st.space("large")
    with st.container(horizontal_alignment="center", gap="xxsmall"):
        st.image(str(Path(__file__).parent / "assets" / "desk.svg"), width=194, alt="")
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
    if mode == "Files only":
        prompts = (
            (
                "Summarize a file",
                "description",
                "What are the main findings in my uploaded document?",
            ),
            ("Compare files", "difference", "Where do the uploaded documents agree or disagree?"),
            prompts[2],
        )
    elif mode == "Web & papers":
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
    st.session_state["max_iterations"] = RESEARCH_MODES[mode]["passes"]


def _update_uploads(key: str) -> None:
    """Save each file on upload instead of rewriting it when a result tab opens."""
    old = st.session_state.get("upload_cache", {})
    saved = {}
    rejected = []
    for file in st.session_state.get(key) or []:
        try:
            saved[file.file_id] = old.get(file.file_id) or save_uploaded_bytes(
                file.name, file.getvalue()
            )
        except (ValueError, OSError) as exc:
            rejected.append(f"{file.name} · {exc}")
    st.session_state["upload_cache"] = saved
    st.session_state["uploaded_docs_meta"] = list(saved.values())
    st.session_state["upload_errors"] = rejected


def _attachments(paused: bool):
    thread_id = st.session_state.thread_id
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
        st.session_state["upload_cache"] = {}
        st.session_state["uploaded_docs_meta"] = []
        st.session_state["upload_errors"] = []


def _composer(*, follow_up: bool, paused: bool) -> str | None:
    with st.container(border=True, gap="xsmall"):
        prompt = st.chat_input(
            "Ask a follow-up question" if follow_up else "Ask a research question",
            key="research_question",
            height=48 if follow_up else 72,
            submit_mode="disable",
            disabled=paused,
        )
        with st.container(horizontal=True, vertical_alignment="center", gap="xsmall"):
            _attachments(paused)
            mode = st.selectbox(
                "Research sources",
                list(RESEARCH_MODES),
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
                st.slider(
                    "Maximum verification passes",
                    1,
                    5,
                    value=int(RESEARCH_MODES[mode]["passes"]),
                    key="max_iterations",
                    persist_state="session",
                )
                st.checkbox(
                    "Ask for clarification when needed",
                    key="enable_hitl",
                    persist_state="session",
                )

        for error in st.session_state.get("upload_errors", []):
            st.error(error)
        uploads = st.session_state.get("uploaded_docs_meta") or []
        if uploads:
            names = ", ".join(item["file_name"] for item in uploads)
            if mode == "Web & papers":
                st.warning(f"Web & papers excludes your files. Change sources to use {names}.")
            else:
                st.caption(f":material/draft: {names}")
        elif mode == "Files only":
            st.caption("Attach a file to search your own documents or data.")

    return prompt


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


def ask_for_clarification(pending: dict) -> str | None:
    st.header("One more detail", anchor=False)
    for question in pending.get("questions", []):
        st.write(question)
    with st.form("clarify"):
        reply = st.text_input("Your clarification", key="hitl_clarification_input")
        if st.form_submit_button(
            "Continue research", icon=":material/play_arrow:", key="resume_research"
        ):
            if reply.strip():
                return reply.strip()
            st.warning("Add a detail to continue.")
    return None


def new_question(query: str, retry: bool):
    """Pass recent messages as context. Only the current run contributes evidence."""
    session = st.session_state
    messages = session.chat_messages
    if retry and messages and messages[-1]["role"] == "assistant":
        del messages[-2:]
    state = create_initial_state(
        query,
        uploaded_documents=session.uploaded_docs_meta,
        conversation_history=messages[-6:],
        allowed_agents=RESEARCH_MODES[session.research_mode]["agents"],
        max_iterations=session.max_iterations,
        requires_human_approval=session.enable_hitl,
    )
    session.last_research_state = None
    session.pop("run_error", None)
    messages.append({"role": "user", "content": query})
    return state


def render_research_assistant() -> None:
    """A new question starts fresh. A clarification resumes the paused graph."""
    session = st.session_state
    last = session.last_research_state
    pending = session.pending_interrupt
    view = st.container()
    prompt = _composer(follow_up=bool(last), paused=bool(pending))
    retry = session.pop("retry_query", None)
    query = (retry or prompt or "").strip()

    if not pending and not query:
        if last:
            with view:
                show_results(last)
                _earlier_questions(session.chat_messages[:-2])
        elif session.get("run_error"):
            view.error(session.run_error)
            view.button(
                "Try again",
                icon=":material/refresh:",
                on_click=_set_question,
                args=(session.chat_messages[-1]["content"],),
            )
        else:
            with view:
                _welcome()
            _examples(session.research_mode)
        return

    with view:
        if pending:
            reply = ask_for_clarification(pending)
            if not reply:
                return
            graph_input = Command(resume=reply)
        else:
            st.header(query, anchor=False)
            graph_input = new_question(query, retry=bool(retry))
        try:
            run_research(graph_input)
        except Exception as exc:
            if pending:
                st.error(f"Research could not resume ({type(exc).__name__}).")
                return
            session.run_error = (
                f"Research failed ({type(exc).__name__}). Check your sources and try again."
            )
    st.rerun()
