"""Agent 10: Report Generation Agent with Markdown, PDF, and DOCX export."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from src.graph.state import ResearchState
from src.llm.model import LLMProviderError, get_llm_with_fallback
from src.llm.prompts import build_agent_prompt
from src.tools.document_tools import (
    export_report_docx,
    export_report_markdown,
    export_report_pdf,
)
from src.utils.logging_config import get_logger

logger = get_logger("agents.report_agent")


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (slug[:48] or "research_report")


def _format_references(sources: list[dict[str, Any]]) -> list[str]:
    if not sources:
        return ["- No external or document sources recorded."]
    lines: list[str] = []
    for src in sources:
        sid = src.get("source_id", "unknown")
        title = src.get("title") or src.get("file_path") or "Untitled Source"
        loc = src.get("url") or src.get("file_path") or ""
        extra = f" — {loc}" if loc else ""
        lines.append(f"- **[{sid}]** {title}{extra}")
    return lines


def _build_deterministic_report(state: ResearchState) -> str:
    query = state.get("user_query", "Research Request")
    verified = state.get("verified_claims") or []
    unsupported = state.get("unsupported_claims") or []
    contradictions = state.get("contradictions") or []
    data_results = state.get("data_analysis_results") or []
    sources = state.get("sources") or []

    lines: list[str] = [
        f"# Research Report: {query}",
        "",
        "## Executive Summary",
        (
            f"This report synthesizes findings across {len(sources)} source(s) "
            f"with {len(verified)} verified/partially-supported claim(s), "
            f"{len(unsupported)} unsupported claim(s), and "
            f"{len(contradictions)} detected contradiction(s)."
        ),
        "",
        "## Key Verified Findings",
    ]

    if verified:
        for item in verified:
            refs = ", ".join(f"[{sid}]" for sid in (item.get("source_ids") or []))
            status_tag = f" ({item.get('status', 'verified')})"
            lines.append(f"- {item.get('claim', '')}{status_tag} {refs}".strip())
    else:
        lines.append("- No verified claims were confirmed from the collected sources.")

    if data_results:
        lines.extend(["", "## Quantitative Data Analysis"])
        for ds in data_results:
            lines.append(
                f"### {ds.get('file_name', 'Dataset')} "
                f"({ds.get('row_count', 0)} rows x {ds.get('column_count', 0)} cols)"
            )
            if ds.get("summary"):
                lines.append(str(ds["summary"]))
            numeric = ds.get("numeric_summary") or {}
            if numeric:
                lines.append("")
                lines.append("| Column | Count | Mean | Std | Min | Median | Max |")
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
                for col, stats in numeric.items():
                    lines.append(
                        f"| {col} | {stats.get('count', 0)} | {stats.get('mean', '-')} | "
                        f"{stats.get('std', '-')} | {stats.get('min', '-')} | "
                        f"{stats.get('median', '-')} | {stats.get('max', '-')} |"
                    )

    if contradictions or unsupported:
        lines.extend(["", "## Contradictions & Evidence Limitations"])
        for c in contradictions:
            lines.append(
                f"- **Contradiction ({c.get('topic', 'General')}):** "
                f"{c.get('description', '')}"
            )
        for u in unsupported:
            lines.append(f"- **Unsupported Claim:** {u.get('claim', '')}")

    lines.extend(["", "## References", *_format_references(sources)])
    return "\n".join(lines)


def run(
    state: ResearchState,
    *,
    llm: Any = None,
    export_formats: list[str] | None = None,
    export_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate the final Markdown report and optional PDF/DOCX export artifacts."""
    markdown_report = ""
    active_llm = llm
    if active_llm is None:
        try:
            active_llm = get_llm_with_fallback(tier="primary", temperature=0.2)
        except LLMProviderError:
            active_llm = None

    if active_llm is not None:
        try:
            prompt = build_agent_prompt(
                "report",
                "User Query: {query}\n"
                "Verified Claims: {verified}\n"
                "Unsupported Claims: {unsupported}\n"
                "Contradictions: {contradictions}\n"
                "Data Analysis Results: {data_results}\n"
                "Sources: {sources}",
            )
            msg = (prompt | active_llm).invoke(
                {
                    "query": state.get("user_query", ""),
                    "verified": json.dumps((state.get("verified_claims") or [])[:20]),
                    "unsupported": json.dumps((state.get("unsupported_claims") or [])[:10]),
                    "contradictions": json.dumps((state.get("contradictions") or [])[:10]),
                    "data_results": json.dumps((state.get("data_analysis_results") or [])[:4]),
                    "sources": json.dumps((state.get("sources") or [])[:25]),
                }
            )
            candidate = str(getattr(msg, "content", msg)).strip()
            if candidate:
                markdown_report = candidate
        except Exception as exc:
            logger.warning("LLM report generation failed (%s); using deterministic template.", exc)

    if not markdown_report:
        markdown_report = _build_deterministic_report(state)

    artifacts: dict[str, str] = {}
    if export_formats:
        out_root = Path(export_dir or os.getenv("EXPORT_DIR", "data/exports"))
        base_name = _slugify(state.get("user_query", "research_report"))
        for fmt in export_formats:
            fmt_clean = fmt.lower().lstrip(".")
            if fmt_clean == "md":
                path = export_report_markdown(markdown_report, out_root / f"{base_name}.md")
                artifacts["md"] = str(path)
            elif fmt_clean == "pdf":
                path = export_report_pdf(markdown_report, out_root / f"{base_name}.pdf")
                artifacts["pdf"] = str(path)
            elif fmt_clean == "docx":
                path = export_report_docx(markdown_report, out_root / f"{base_name}.docx")
                artifacts["docx"] = str(path)

    return {
        "final_answer": markdown_report,
        "report_artifacts": artifacts,
        "completion_status": "completed",
        "agent_execution_results": [
            {
                "agent": "report",
                "status": "completed",
                "exported_formats": list(artifacts.keys()),
            }
        ],
    }
