"""Pure UI state, upload validation, mode routing, and export helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from src.graph.nodes import AgentHandlers
from src.graph.state import ResearchState, create_initial_state
from src.tools.document_tools import (
    ALLOWED_UPLOAD_EXTENSIONS,
    export_report_docx,
    export_report_markdown,
    export_report_pdf,
    validate_uploaded_file,
)

RESEARCH_MODES: dict[str, dict[str, Any]] = {
    "Comprehensive (All Sources)": {
        "label": "All sources",
        "description": "Uses your files, web search and academic papers.",
        "allowed_agents": {"knowledge", "web", "academic", "data_analysis"},
        "default_max_iterations": 3,
    },
    "Document & Data Focused": {
        "label": "Files only",
        "description": "Searches only your attached documents and datasets.",
        "allowed_agents": {"knowledge", "data_analysis"},
        "default_max_iterations": 2,
    },
    "Web + Academic Only": {
        "label": "Web & papers",
        "description": "Searches the web, arXiv and Semantic Scholar.",
        "allowed_agents": {"web", "academic"},
        "default_max_iterations": 2,
    },
    "Fast Overview (1 Pass)": {
        "label": "Quick overview",
        "description": "Uses all sources with one verification pass by default.",
        "allowed_agents": {"knowledge", "web", "academic", "data_analysis"},
        "default_max_iterations": 1,
    },
}


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "uploaded_file"


def save_uploaded_bytes(
    filename: str,
    data: bytes,
    *,
    upload_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Persist uploaded file bytes safely and validate type, size, and signature."""
    target_dir = Path(upload_dir or os.getenv("UPLOAD_DIR", "data/uploads"))
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension {ext!r}. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}"
        )

    dest = target_dir / safe_name
    dest.write_bytes(data)

    try:
        validated = validate_uploaded_file(dest)
    except Exception:
        dest.unlink(missing_ok=True)
        raise

    return {
        "file_name": validated.name,
        "file_path": str(validated),
        "file_type": validated.suffix.lower().lstrip("."),
        "size_kb": round(validated.stat().st_size / 1024, 1),
    }


def build_mode_handlers(mode_name: str) -> AgentHandlers | None:
    """Return customized supervisor handlers when a research mode filters agents."""
    cfg = RESEARCH_MODES.get(mode_name)
    if not cfg:
        return None

    allowed = set(cfg["allowed_agents"])
    if allowed == {"knowledge", "web", "academic", "data_analysis"}:
        return None

    from src.agents import supervisor as base_supervisor

    def filtered_supervisor(state: ResearchState) -> dict[str, Any]:
        out = base_supervisor.run(state)
        filtered = [a for a in (out.get("selected_agents") or []) if a in allowed]
        out["selected_agents"] = filtered
        out["current_route"] = "dispatch" if filtered else "evidence_collector"
        return out

    return AgentHandlers(supervisor=filtered_supervisor)


def prepare_research_state(
    user_query: str,
    *,
    uploaded_documents: list[dict[str, Any]] | None = None,
    conversation_history: list[dict[str, str]] | None = None,
    mode_name: str = "Comprehensive (All Sources)",
    max_iterations: int | None = None,
    requires_human_approval: bool = False,
) -> ResearchState:
    """Build an initial ``ResearchState`` respecting the selected UI research mode."""
    cfg = RESEARCH_MODES.get(mode_name, RESEARCH_MODES["Comprehensive (All Sources)"])
    resolved_iters = max_iterations or int(cfg["default_max_iterations"])
    return create_initial_state(
        user_query,
        uploaded_documents=uploaded_documents,
        conversation_history=conversation_history,
        max_iterations=resolved_iters,
        requires_human_approval=requires_human_approval,
    )


def format_agent_status_rows(state: dict[str, Any]) -> list[dict[str, str]]:
    """Summarize per-agent execution status cleanly without exposing private CoT."""
    rows: list[dict[str, str]] = []
    for item in state.get("agent_execution_results") or []:
        agent = str(item.get("agent", "unknown"))
        status = str(item.get("status", "unknown"))
        details_parts: list[str] = []
        for key in (
            "chunks_retrieved",
            "results_kept",
            "papers_found",
            "datasets_analyzed",
            "verified_count",
            "unsupported_count",
            "contradiction_count",
            "iteration",
            "reason",
            "error",
        ):
            if key in item and item[key] is not None:
                details_parts.append(f"{key}={item[key]}")
        rows.append(
            {
                "Agent": agent,
                "Status": status,
                "Summary": ", ".join(details_parts) if details_parts else "Executed",
            }
        )
    return rows


def export_report_files(
    markdown_text: str,
    *,
    base_name: str = "research_report",
    export_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Generate Markdown, PDF, and DOCX files for download."""
    out_dir = Path(export_dir or os.getenv("EXPORT_DIR", "data/exports"))
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", base_name.strip().lower()).strip("_")[:48]
    stem = slug or "research_report"

    return {
        "md": export_report_markdown(markdown_text, out_dir / f"{stem}.md"),
        "pdf": export_report_pdf(markdown_text, out_dir / f"{stem}.pdf"),
        "docx": export_report_docx(markdown_text, out_dir / f"{stem}.docx"),
    }
