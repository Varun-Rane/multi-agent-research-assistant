"""Agent 7: Data Analysis Agent using restricted Pandas/NumPy execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.graph.state import ResearchState
from src.llm.model import LLMProviderError, get_llm_with_fallback
from src.llm.prompts import build_agent_prompt
from src.tools.document_tools import ALLOWED_DATA_EXTENSIONS
from src.tools.python_executor import profile_tabular_dataset
from src.utils.logging_config import get_logger

logger = get_logger("agents.data_analysis_agent")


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
            logger.warning("Failed profiling dataset %s: %s", path, exc)
            failures.append({"file": path.name, "error": str(exc)})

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

    interpretation = ""
    active_llm = llm
    if active_llm is None:
        try:
            active_llm = get_llm_with_fallback(tier="fast", temperature=0.0)
        except LLMProviderError:
            active_llm = None

    if active_llm is not None:
        try:
            compact_profiles = [
                {
                    "file_name": p["file_name"],
                    "row_count": p["row_count"],
                    "column_count": p["column_count"],
                    "numeric_summary": p["numeric_summary"],
                    "top_correlations": p["top_correlations"],
                }
                for p in profiles
            ]
            prompt = build_agent_prompt(
                "data_analysis",
                "User Query: {query}\n\nComputed Dataset Profiles:\n{profiles}",
            )
            msg = (prompt | active_llm).invoke(
                {
                    "query": state.get("user_query", ""),
                    "profiles": json.dumps(compact_profiles, indent=2),
                }
            )
            interpretation = str(getattr(msg, "content", msg)).strip()
        except Exception as exc:
            logger.warning("Data Analysis LLM interpretation failed (%s).", exc)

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
                "agent": "data_analysis",
                "status": "completed",
                "datasets_analyzed": len(profiles),
                "failures": failures,
            }
        ],
    }
