"""Streamlit application entrypoint for the Autonomous Multi-Agent Research System."""

from __future__ import annotations

import logging
import os
import sys
import uuid
from contextlib import closing
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Ensure project root is importable when launched via `streamlit run app/main.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.assistant import render_research_assistant, restore_chat  # noqa: E402
from app.views import (  # noqa: E402
    render_academic_research,
    render_data_analysis,
    render_document_intelligence,
    render_research_history,
    render_settings,
)
from src.llm import LLMSettings, _is_placeholder_secret  # noqa: E402
from src.memory import get_sqlite_checkpointer, list_chats  # noqa: E402

SECTIONS = {
    "Assistant": (render_research_assistant, "forum"),
    "History": (render_research_history, "history"),
    "Documents": (render_document_intelligence, "description"),
    "Papers": (render_academic_research, "school"),
    "Data analysis": (render_data_analysis, "bar_chart"),
    "Settings": (render_settings, "settings"),
}


def _start_new_thread() -> None:
    st.session_state["thread_id"] = f"research_{uuid.uuid4().hex}"
    _clear_thread_state()


def _clear_thread_state() -> None:
    """Discard the prior thread's view, attachments and pending resume action."""
    st.session_state["chat_messages"] = []
    st.session_state["last_research_state"] = None
    st.session_state["pending_interrupt"] = None
    st.session_state["uploaded_docs_meta"] = []
    st.session_state["saved_files"] = []
    st.session_state.setdefault("max_iterations", 3)
    st.session_state["result_view"] = "Answer"
    for key in (
        "upload_errors",
        "upload_cache",
        "retry_query",
        "missing_files",
        "run_error",
    ):
        st.session_state.pop(key, None)


def open_chat(thread_id: str) -> None:
    st.session_state.thread_id = thread_id
    _clear_thread_state()
    restore_chat(thread_id)


def _use_thread_id():
    thread_id = st.session_state.thread_id.strip()
    if thread_id:
        open_chat(thread_id)
    else:
        _start_new_thread()


def recent_chats(page) -> None:
    with st.container(gap=None):
        st.caption("Recent chats")
        if not st.session_state.chats:
            st.caption("Your first question will appear here.")
        for chat in st.session_state.chats[:6]:
            thread = chat["thread_id"]
            active = thread == st.session_state.thread_id
            if st.button(
                chat["title"][:100],
                key=f"recent_{thread}",
                wrap=False,
                icon=":material/pause_circle:"
                if chat["status"] == "awaiting_clarification"
                else ":material/chat_bubble:",
                type="secondary" if active else "tertiary",
                width="content",
                on_click=open_chat,
                args=(thread,),
            ):
                st.switch_page(page)


def render_sidebar(pages):
    with st.sidebar:
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.image(str(Path(__file__).parent / "assets" / "mark.svg"), width=44, alt="")
            st.subheader("Research Desk", anchor=False)
        if st.button(
            "New chat",
            icon=":material/add:",
            type="primary",
            key="new_research",
            width="stretch",
            on_click=_start_new_thread,
        ):
            st.switch_page(pages["Assistant"])

        with st.container(gap="xsmall"):
            st.page_link(pages["Assistant"], width="stretch")
            st.page_link(pages["History"], label="All chats", width="stretch")
        recent_chats(pages["Assistant"])
        with st.container(gap="xsmall"):
            st.caption("Research tools")
            for name in ("Documents", "Papers", "Data analysis"):
                st.page_link(pages[name], width="stretch")

        with st.container(gap="xsmall"):
            st.divider()
            st.page_link(pages["Settings"], width="stretch")
            with st.popover("Thread", icon=":material/tag:", type="tertiary"):
                st.text_input("Thread ID", key="thread_id", on_change=_use_thread_id)
                st.caption("Open a saved chat by its ID.")
            settings = st.session_state.get("model_settings") or LLMSettings()
            if all(
                _is_placeholder_secret(token)
                for token in (settings.groq_api_key, settings.huggingfacehub_api_token)
            ):
                st.caption(":material/info: No AI key · Basic analysis only")


def main() -> None:
    """Create the six pages, then run only the one the user selected."""
    load_dotenv()
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())
    if st.session_state.pop("reset_active", False) or "thread_id" not in st.session_state:
        _start_new_thread()
    pages = {
        label: st.Page(
            render,
            title=label,
            icon=f":material/{icon}:",
            url_path=label.lower().replace(" ", "-"),
            default=label == "Assistant",
        )
        for label, (render, icon) in SECTIONS.items()
    }
    current = st.navigation(list(pages.values()), position="hidden")
    st.set_page_config(
        layout="wide",
        page_title=f"{current.title} · Research Desk",
        page_icon=":material/auto_stories:",
    )

    if chosen := st.session_state.pop("open_chat_id", None):
        open_chat(chosen)
        if current.title != "Assistant":
            st.switch_page(pages["Assistant"])

    st.session_state.setdefault("saved_files", [])
    if current.title != "Assistant" and st.session_state.get("upload_cache"):
        # Streamlit drops the upload widget when switching pages. Keep the saved paths.
        st.session_state.saved_files = st.session_state.uploaded_docs_meta.copy()
        st.session_state.upload_cache = {}
    saver = get_sqlite_checkpointer()
    with closing(saver.conn):
        st.session_state.chats = list_chats(saver, st.session_state.setdefault("titles", {}))
    render_sidebar(pages)

    with st.container(horizontal_alignment="center"):
        with st.container(width=1100):
            current.run()


if __name__ == "__main__":
    main()
