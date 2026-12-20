"""Agent 10: Report Generation Agent with Markdown, PDF, and DOCX export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.llm import invoke_agent_llm
from src.metrics import extract_inline_citations
from src.state import CompletionStatus, ResearchState
from src.tools.document_tools import export_report_files


def _format_references(sources: list[dict[str, Any]]) -> list[str]:
    if not sources:
        return ["- No external or document sources recorded."]
    lines: list[str] = []
    for src in sources:
        sid = src.get("source_id", "unknown")
        filename = Path(src.get("file_path") or "").name
        title = src.get("title") or filename or "Untitled source"
        extra = f" — {src['url']}" if src.get("url") else ""
        if src.get("page") is not None:
            extra += f" · Page {src['page']}"
        lines.append(f"- **[{sid}]** {title}{extra}")
    return lines


def dataset_table(ds: dict) -> list[str]:
    lines = []
    lines.append(f"### {ds.get('file_name', 'Dataset')} [{ds['source_id']}]")
    lines.append(f"Rows · {ds['row_count']}  |  Columns · {ds['column_count']}")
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
    return lines


def _build_deterministic_report(state: ResearchState) -> str:
    query = state.get("user_query", "Research Request")
    verified = state.get("verified_claims") or []
    unsupported = state.get("unsupported_claims") or []
    contradictions = state.get("contradictions") or []
    cited = {sid for item in verified for sid in item.get("source_ids", [])}
    # Refinement can profile a dataset more than once. Report each cited table once.
    data_results = {
        ds["source_id"]: ds
        for ds in state.get("data_analysis_results", [])
        if ds.get("source_id") in cited and "row_count" in ds and "column_count" in ds
    }
    sources = [src for src in state.get("sources", []) if src.get("source_id") in cited]

    lines: list[str] = [
        f"# Research Report: {query}",
        "",
        "## Verified findings",
    ]

    if verified:
        for item in verified:
            refs = ", ".join(f"[{sid}]" for sid in (item.get("source_ids") or []))
            lines.append(f"- {item.get('claim', '')} {refs}".strip())
    else:
        lines.append("- No verified claims were confirmed from the collected sources.")

    if data_results:
        lines.extend(["", "## Dataset statistics"])
        for ds in data_results.values():
            lines.extend(dataset_table(ds))

    if contradictions or unsupported:
        lines.extend(["", "## Evidence limitations"])
        for c in contradictions:
            lines.append(
                f"- **Contradiction ({c.get('topic', 'General')}):** {c.get('description', '')}"
            )
        if unsupported:
            lines.append(
                f"- Claims without full source support were excluded ({len(unsupported)})."
            )

    lines.extend(["", "## References", *_format_references(sources)])
    return "\n".join(lines)


def report_warnings(state: ResearchState):
    events = state.get("agent_execution_results") or []
    failures = {e["agent"] for e in events if e.get("status") == "failed"}
    failures.update(e["agent"] for e in state.get("errors", []))
    warnings = [
        f"{e['agent']} — {e.get('reason') or 'Execution was limited.'}"
        for e in events
        if e.get("status") == "degraded"
    ]
    if failures:
        warnings.append(f"Failed agents include {', '.join(sorted(failures))}.")
    if state.get("unsupported_claims") or state.get("contradictions"):
        warnings.append("Some claims or contradictions remain unresolved.")
    if state.get("current_route") == "needs_more_research":
        warnings.append("Verification found insufficient evidence.")
    return warnings, failures


def draft_report(state: ResearchState, llm):
    """Only give the model sources cited by the selected claims."""
    verified = state["verified_claims"][:20]
    cited = {sid for claim in verified for sid in claim.get("source_ids", [])}
    sources = [s for s in state.get("sources", []) if s.get("source_id") in cited]
    allowed = {s["source_id"] for s in sources}
    markdown_report, event = invoke_agent_llm(
        "report",
        "User Query: {query}\nVerified Claims: {verified}\n"
        "Unresolved Claims: {unsupported}\nContradictions: {contradictions}\n"
        "Sources: {sources}",
        {
            "query": state.get("user_query", ""),
            "verified": json.dumps(verified),
            "unsupported": json.dumps((state.get("unsupported_claims") or [])[:10]),
            "contradictions": json.dumps((state.get("contradictions") or [])[:10]),
            "sources": json.dumps(sources),
        },
        tier="primary",
        temperature=0.2,
        fallback="Used the deterministic report template.",
        llm=llm,
    )
    if markdown_report:
        refs = set(extract_inline_citations(markdown_report))
        if not refs or not refs <= allowed:
            markdown_report = None
            event.update(
                status="degraded",
                reason="Missing or invalid citations. Used the deterministic report template.",
            )
    return markdown_report, event


def write_report(
    state: ResearchState,
    *,
    llm: Any = None,
    export_formats: list[str] | None = None,
    export_dir: str | Path | None = None,
) -> ResearchState:
    """Generate the final Markdown report and optional PDF/DOCX export artifacts."""
    verified = state.get("verified_claims") or []
    warnings, failures = report_warnings(state)
    markdown_report = None
    event = {"agent": "report", "status": "completed"}
    if not verified:
        warnings.append("No verified findings are available. No synthesis was attempted.")
    else:
        markdown_report, event = draft_report(state, llm)
        if event["status"] == "degraded":
            warnings.append(event["reason"])

    if not markdown_report:
        markdown_report = _build_deterministic_report(state)

    status: CompletionStatus = "completed"
    if warnings:
        status = "failed" if failures and not verified else "degraded"
        heading = "Research failed" if status == "failed" else "Degraded execution"
        details = "\n".join(f"- {msg}" for msg in dict.fromkeys(warnings))
        markdown_report = f"{markdown_report}\n\n## {heading}\n\n{details}"
        event["status"] = status
        event.setdefault("reason", heading)

    files = export_report_files(
        markdown_report,
        base_name=state.get("user_query", "research_report"),
        export_dir=export_dir,
        formats=export_formats or [],
    )
    event["exported_formats"] = list(files)
    return {
        "final_answer": markdown_report,
        "report_artifacts": {fmt: str(path) for fmt, path in files.items()},
        "completion_status": status,
        "agent_execution_results": [event],
    }
