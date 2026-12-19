"""Streamlit application entrypoint for the Autonomous Multi-Agent Research System."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
load_dotenv()

# Ensure project root is importable when launched via `streamlit run app/main.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.components import (  # noqa: E402
    render_academic_research,
    render_data_analysis,
    render_document_intelligence,
    render_research_assistant,
    render_research_history,
    render_settings,
    render_sidebar,
)


def main() -> None:
    """Configure page metadata and route to the selected workspace section."""
    st.set_page_config(
        page_title="Autonomous Multi-Agent Research System",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    cfg = render_sidebar()
    section = cfg["section"]

    if section == "Research Assistant":
        render_research_assistant(cfg)
    elif section == "Document Intelligence":
        render_document_intelligence()
    elif section == "Academic Research":
        render_academic_research()
    elif section == "Data Analysis":
        render_data_analysis()
    elif section == "Research History":
        render_research_history(cfg["thread_id"])
    elif section == "Settings":
        render_settings()


if __name__ == "__main__":
    main()
