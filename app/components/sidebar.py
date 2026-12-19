"""Sidebar navigation and global research configuration component."""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st

from app.components.state_helpers import RESEARCH_MODES
from src.llm.model import LLMSettings, _is_placeholder_secret

SECTIONS: tuple[str, ...] = (
    "Research Assistant",
    "Document Intelligence",
    "Academic Research",
    "Data Analysis",
    "Research History",
    "Settings",
)


def _start_new_thread() -> None:
    """Runs before widgets are created, so changing thread_id here is allowed."""
    st.session_state["thread_id"] = f"research_{uuid.uuid4().hex[:8]}"
    st.session_state["chat_messages"] = []
    st.session_state["last_research_state"] = None
    st.session_state["pending_interrupt"] = None
    st.session_state["prepared_exports"] = None


def render_sidebar() -> dict[str, Any]:
    """Render the navigation sidebar and return active session configuration."""
    with st.sidebar:
        st.title("Multi-Agent Research")
        st.caption("Autonomous LangGraph + RAG System")

        section = st.radio(
            "Workspace Section",
            options=list(SECTIONS),
            key="active_section",
        )

        st.divider()
        mode = st.selectbox(
            "Research Mode",
            options=list(RESEARCH_MODES.keys()),
            key="research_mode",
        )
        st.caption(RESEARCH_MODES[mode]["description"])

        max_iters = st.slider(
            "Max Verification Loops",
            min_value=1,
            max_value=5,
            value=int(RESEARCH_MODES[mode]["default_max_iterations"]),
            key="max_iterations",
        )
        enable_hitl = st.checkbox(
            "Enable Clarification Pause (HITL)",
            value=False,
            key="enable_hitl",
        )

        st.divider()
        if "thread_id" not in st.session_state:
            st.session_state["thread_id"] = f"research_{uuid.uuid4().hex[:8]}"

        st.text_input("Active Thread ID", key="thread_id")
        st.button(
            "New Research Thread",
            use_container_width=True,
            on_click=_start_new_thread,
        )

        st.divider()
        settings = LLMSettings()
        groq_ok = not _is_placeholder_secret(settings.groq_api_key)
        hf_ok = not _is_placeholder_secret(settings.huggingfacehub_api_token)
        if groq_ok:
            st.success(f"LLM: Groq ({settings.groq_model_primary})")
        elif hf_ok:
            st.success(f"LLM: Hugging Face ({settings.hf_model_id})")
        else:
            st.warning("LLM key not set — deterministic fallback active. Configure in Settings.")

    return {
        "section": section,
        "mode": mode,
        "max_iterations": max_iters,
        "enable_hitl": enable_hitl,
        "thread_id": st.session_state["thread_id"],
    }
