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

from app.components import render_sidebar  # noqa: E402


def main() -> None:
    """Configure the workspace and open the selected page."""
    st.set_page_config(layout="wide", initial_sidebar_state="auto")
    render_sidebar()


if __name__ == "__main__":
    main()
