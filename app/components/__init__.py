"""Streamlit UI component package."""

from app.components.research_view import render_research_assistant
from app.components.sidebar import SECTIONS, render_sidebar
from app.components.specialized_views import (
    render_academic_research,
    render_data_analysis,
    render_document_intelligence,
    render_research_history,
    render_settings,
)

__all__ = [
    "SECTIONS",
    "render_academic_research",
    "render_data_analysis",
    "render_document_intelligence",
    "render_research_assistant",
    "render_research_history",
    "render_settings",
    "render_sidebar",
]
