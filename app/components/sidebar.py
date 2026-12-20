"""Workspace navigation and research thread controls."""

from __future__ import annotations

import uuid
from pathlib import Path

import streamlit as st

from app.components.research_view import render_research_assistant
from app.components.specialized_views import (
    render_academic_research,
    render_data_analysis,
    render_document_intelligence,
    render_research_history,
    render_settings,
)
from src.llm.model import LLMSettings, _is_placeholder_secret

SECTIONS = {
    "Assistant": (render_research_assistant, "forum"),
    "History": (render_research_history, "history"),
    "Documents": (render_document_intelligence, "description"),
    "Papers": (render_academic_research, "school"),
    "Data analysis": (render_data_analysis, "bar_chart"),
    "Settings": (render_settings, "settings"),
}


def _start_new_thread() -> None:
    st.session_state["thread_id"] = f"research_{uuid.uuid4().hex[:8]}"
    _clear_thread_state()


def _clear_thread_state() -> None:
    """Discard the prior thread's view, attachments and pending resume action."""
    st.session_state["chat_messages"] = []
    st.session_state["last_research_state"] = None
    st.session_state["pending_interrupt"] = None
    st.session_state["prepared_exports"] = None
    st.session_state["uploaded_docs_meta"] = []
    for key in (
        "upload_errors",
        "retry_query",
        "history_snapshots",
        "history_thread_lookup",
        "run_error",
    ):
        st.session_state.pop(key, None)


def render_sidebar() -> None:
    """Keep global navigation and thread controls mounted across page changes."""
    if "thread_id" not in st.session_state:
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
        page_title=f"{current.title} · Research Desk", page_icon=":material/auto_stories:"
    )

    with st.sidebar:
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.image(str(Path(__file__).parent.parent / "assets" / "mark.svg"), width=36, alt="")
            st.subheader("Research Desk", anchor=False)
        if st.button(
            "New research",
            icon=":material/add:",
            type="primary",
            key="new_research",
            width="stretch",
            on_click=_start_new_thread,
        ):
            st.switch_page(pages["Assistant"])

        with st.container(gap="xsmall"):
            st.caption("Workspace")
            st.page_link(pages["Assistant"], width="stretch")
            st.page_link(pages["History"], width="stretch")
        with st.container(gap="xsmall"):
            st.caption("Research tools")
            for name in ("Documents", "Papers", "Data analysis"):
                st.page_link(pages[name], width="stretch")

        with st.container(gap="xsmall"):
            st.caption("Preferences")
            st.page_link(pages["Settings"], width="stretch")
            with st.popover("Thread", icon=":material/tag:", type="tertiary"):
                st.text_input("Thread ID", key="thread_id", on_change=_clear_thread_state)
                st.caption("Changing the ID clears this view. Find saved runs in History.")
            settings = LLMSettings()
            if all(
                _is_placeholder_secret(token)
                for token in (settings.groq_api_key, settings.huggingfacehub_api_token)
            ):
                st.caption(":material/info: No AI key · Basic analysis only")

    with st.container(horizontal_alignment="center"):
        with st.container(width=860):
            current.run()
