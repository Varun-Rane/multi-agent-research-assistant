"""Ask a question, run the graph, and display its latest answer."""

import os
from contextlib import closing
from pathlib import Path

import streamlit as st
from langgraph.types import Command

from app.results import reader_citations, show_results
from src.llm import session_settings
from src.memory import chat_messages, get_sqlite_checkpointer, make_thread_config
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
        "description": "Uses all sources with up to one extra research round by default.",
    },
}


def restore_chat(thread_id: str):
    """Reopen a saved result or a clarification without running the graph again."""
    session = st.session_state
    config = make_thread_config(thread_id)
    saver = get_sqlite_checkpointer()
    with closing(saver.conn):
        snapshot = build_workflow(checkpointer=saver).get_state(config)
        if not snapshot.values:
            return
        session.chat_messages = chat_messages(saver, thread_id)

    state = snapshot.values
    session.max_iterations = state.get("max_iterations", 3)
    session.enable_hitl = state.get("requires_human_approval", False)
    allowed = state.get("allowed_agents")
    mode = "Quick overview" if session.max_iterations == 1 else "All sources"
    if allowed is not None:
        mode = next(
            (name for name, cfg in RESEARCH_MODES.items() if cfg["agents"] == allowed), "Files only"
        )
    session.research_mode = state.get("research_mode") or mode

    root = Path(os.getenv("UPLOAD_DIR", "data/uploads")).resolve()
    for doc in state.get("uploaded_documents", []):
        path = Path(doc.get("file_path", "")).resolve()
        if path.is_relative_to(root) and path.is_file():
            session.saved_files.append(doc)
        else:
            session.setdefault("missing_files", []).append(path.name)
    if snapshot.interrupts:
        session.pending_interrupt = snapshot.interrupts[0].value
        session.chat_messages.append({"role": "user", "content": state["user_query"]})
    elif state.get("final_answer"):
        session.last_research_state = state
        if state.get("structured_query", {}).get("article_topic"):
            session.result_view = "Report"
    else:
        session.run_error = "This run stopped before a report was saved."
        session.chat_messages.append({"role": "user", "content": state.get("user_query", "")})


def run_research(graph_input):
    """Stream node progress and keep the checkpoint open until the last update."""
    config = make_thread_config(st.session_state.thread_id)
    saver = get_sqlite_checkpointer()
    with (
        session_settings(st.session_state.get("model_settings")),
        closing(saver.conn),
        st.status("Starting research…", type="compact") as progress,
    ):
        graph = build_workflow(checkpointer=saver)
        for update in graph.stream(graph_input, config=config, stream_mode="updates"):
            for node in update:
                if node == "__interrupt__":
                    st.session_state.pending_interrupt = update[node][0].value
                    return
                label = node.replace("_", " ").capitalize()
                if node == "supervisor":
                    tasks = update[node].get("research_plan", [])
                    running = [
                        t["agent"].replace("_", " ") for t in tasks if t.get("status") == "running"
                    ]
                    if running:
                        label = "Researching · " + ", ".join(running)
                progress.update(label=label)
                st.caption(label)
        result = graph.get_state(config).values
    st.session_state.pending_interrupt = None
    st.session_state.last_research_state = result
    st.session_state.chat_messages[-1]["content"] = result["user_query"]
    st.session_state.chat_messages.append({"role": "assistant", "content": result["final_answer"]})
    article = result.get("structured_query", {}).get("article_topic")
    st.session_state.result_view = "Report" if article else "Answer"


def _set_question(question: str) -> None:
    st.session_state["research_question"] = question


def _welcome() -> None:
    with st.container(horizontal_alignment="center", gap="xxsmall"):
        st.image(str(Path(__file__).parent / "assets" / "desk.svg"), width=260, alt="")
        st.title("What are you investigating?", anchor=False, text_alignment="center")
        st.markdown(
            "Compare your data with published research and trace each finding to its source.",
            text_alignment="center",
        )


def _examples(mode: str) -> None:
    prompts = (
        (
            "Compare benchmarks",
            "query_stats",
            "Compare mean accuracy and latency in my uploaded ML benchmark dataset with "
            "published results. Check that the metrics and units match, flag any "
            "contradictions and cite the sources.",
        ),
        (
            "Explore papers",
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
        prompts = (
            (
                "Compare methods",
                "compare_arrows",
                "How do keyword and vector search compare for document retrieval?",
            ),
            prompts[1],
        )
    with st.grid(len(prompts), gap="small"):
        for label, icon, prompt in prompts:
            st.button(
                label,
                icon=f":material/{icon}:",
                key=f"example_{icon}",
                width="stretch",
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
            rejected.append(f"{file.name} · Upload failed ({type(exc).__name__}).")
    st.session_state["upload_cache"] = saved
    st.session_state["upload_errors"] = rejected


def _attachments(paused: bool):
    thread_id = st.session_state.thread_id
    key = f"assistant_uploader_{thread_id}"
    with st.popover("Attach", icon=":material/attach_file:", disabled=paused):
        if st.session_state.saved_files:
            st.caption("From this chat")
            for index, doc in enumerate(st.session_state.saved_files):
                if st.button(
                    f"Remove {doc['file_name']}",
                    icon=":material/close:",
                    key=f"remove_{index}",
                    disabled=paused,
                ):
                    st.session_state.saved_files.remove(doc)
                    st.rerun()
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
        st.session_state["upload_errors"] = []
    st.session_state.uploaded_docs_meta = [
        *st.session_state.saved_files,
        *st.session_state.get("upload_cache", {}).values(),
    ]


def _composer(*, follow_up: bool, paused: bool) -> str | None:
    with st.container(border=True, gap="xsmall"):
        prompt = st.chat_input(
            "Ask a follow-up question"
            if follow_up
            else "Ask a question or describe what you want to investigate…",
            key="research_question",
            height=64 if follow_up else 96,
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
                width=210,
                persist_state="session",
                label_visibility="collapsed",
                on_change=_change_mode,
                disabled=paused,
            )
            assert mode is not None
            with st.popover("Options", icon=":material/tune:", type="tertiary", disabled=paused):
                st.caption(RESEARCH_MODES[mode]["description"])
                st.slider(
                    "Maximum extra research rounds",
                    1,
                    5,
                    key="max_iterations",
                    persist_state="session",
                )
                st.checkbox(
                    "Ask for clarification when needed",
                    key="enable_hitl",
                    persist_state="session",
                )

        files = st.session_state.uploaded_docs_meta
        missing = set(st.session_state.get("missing_files", [])) - {f["file_name"] for f in files}
        if missing:
            st.warning(f"Reattach missing files to use them again · {', '.join(sorted(missing))}")
        for error in st.session_state.get("upload_errors", []):
            st.error(error)
        if files:
            names = ", ".join(item["file_name"] for item in files)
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
    with st.expander("Earlier questions", icon=":material/history:", expanded=True):
        for index, message in enumerate(messages):
            if message["role"] != "assistant" or not index:
                continue
            with st.expander(
                messages[index - 1]["content"],
                key=f"earlier_{st.session_state.thread_id}_{index}",
                on_change="rerun",
            ) as previous:
                if previous.open:
                    st.markdown(reader_citations(message["content"]))


def ask_for_clarification(pending: dict) -> str | None:
    st.header("One more detail", anchor=False)
    st.write(pending.get("original_query", ""))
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
    state["research_mode"] = session.research_mode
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
            view.write(session.chat_messages[-1]["content"])
            _earlier_questions(session.chat_messages[:-1])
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
                _earlier_questions(session.chat_messages[:-1])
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
