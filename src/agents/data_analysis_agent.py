"""Agent 7: Data Analysis Agent using restricted Pandas/NumPy execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.graph.state import ResearchState
from src.llm.model import invoke_agent_llm
from src.tools.document_tools import ALLOWED_DATA_EXTENSIONS
from src.tools.python_executor import profile_tabular_dataset


def _extract_tabular_paths(uploaded_documents: list[dict[str, Any]]) -> list[Path]:
    paths: list[Path] = []
    for item in uploaded_documents:
        raw_path = str(item.get("file_path") or "").strip()
        if not raw_path:
            continue
        p = Path(raw_path)
        if p.suffix.lower() in ALLOWED_DATA_EXTENSIONS and p.is_file():
            paths.append(p)
    return paths


def run(state: ResearchState, *, llm: Any = None) -> dict[str, Any]:
    """Profile uploaded CSV/Excel datasets and return deterministic numeric findings."""
    data_paths = _extract_tabular_paths(state.get("uploaded_documents") or [])
    if not data_paths:
        return {
            "data_analysis_results": [],
            "agent_execution_results": [
                {
                    "agent": "data_analysis",
                    "status": "skipped",
                    "reason": "No valid CSV/Excel datasets provided.",
                }
            ],
        }

    profiles: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for idx, path in enumerate(data_paths, start=1):
        try:
            profile = profile_tabular_dataset(path)
            source_id = f"data_{idx}_{path.stem}"
            profile["source_id"] = source_id
            profile["agent"] = "data_analysis"
            profiles.append(profile)
            sources.append(
                {
                    "source_id": source_id,
                    "title": f"Dataset: {path.name}",
                    "file_path": str(path),
                    "type": "dataset",
                }
            )
        except Exception as exc:
            failures.append({"file": path.name, "error": type(exc).__name__})

    if not profiles:
        return {
            "data_analysis_results": [],
            "errors": [
                {"agent": "data_analysis", "error_type": "DatasetError", "message": str(f)}
                for f in failures
            ],
            "agent_execution_results": [
                {"agent": "data_analysis", "status": "failed", "failures": failures}
            ],
        }

    compact_profiles = [
        {
            k: p[k]
            for k in (
                "file_name",
                "row_count",
                "column_count",
                "numeric_summary",
                "top_correlations",
            )
        }
        for p in profiles
    ]
    interpretation, event = invoke_agent_llm(
        "data_analysis",
        "User Query: {query}\n\nComputed Dataset Profiles:\n{profiles}",
        {"query": state.get("user_query", ""), "profiles": json.dumps(compact_profiles)},
        tier="fast",
        temperature=0.0,
        fallback="Used computed dataset statistics without interpretation.",
        llm=llm,
    )
    if failures:
        event["status"] = "degraded"
        event["reason"] = (event.get("reason", "") + " Some datasets could not be read.").strip()

    for idx, prof in enumerate(profiles):
        if idx == 0 and interpretation:
            prof["summary"] = interpretation
        else:
            prof["summary"] = (
                f"Dataset '{prof['file_name']}' contains {prof['row_count']} rows "
                f"and {prof['column_count']} columns."
            )

    return {
        "data_analysis_results": profiles,
        "sources": sources,
        "agent_execution_results": [
            {
                **event,
                "datasets_analyzed": len(profiles),
                "failures": failures,
            }
        ],
    }
