"""Agent 6: Academic Research Agent."""

from __future__ import annotations

import os
from typing import Any

from src.graph.state import ResearchState
from src.llm.model import LLMProviderError, get_llm_with_fallback
from src.llm.prompts import build_agent_prompt
from src.tools.academic_search import CombinedAcademicSearch
from src.utils.logging_config import get_logger

logger = get_logger("agents.academic_agent")


def _task_query_for(state: ResearchState) -> str:
    for task in state.get("research_plan") or []:
        if task.get("agent") == "academic" and task.get("description"):
            return str(task["description"])
    return state.get("user_query", "")


def run(
    state: ResearchState,
    *,
    search_client: CombinedAcademicSearch | None = None,
    llm: Any = None,
) -> dict[str, Any]:
    """Query arXiv and Semantic Scholar and summarize academic findings."""
    query = _task_query_for(state)
    max_results = int(os.getenv("ACADEMIC_MAX_RESULTS", "5"))
    client = search_client or CombinedAcademicSearch()

    papers, warnings = client.search(query, max_results=max_results)
    if not papers:
        return {
            "academic_evidence": [],
            "agent_execution_results": [
                {
                    "agent": "academic",
                    "status": "completed",
                    "papers_found": 0,
                    "warnings": warnings,
                }
            ],
        }

    academic_summary = ""
    active_llm = llm
    if active_llm is None:
        try:
            active_llm = get_llm_with_fallback(tier="fast", temperature=0.1)
        except LLMProviderError:
            active_llm = None

    if active_llm is not None:
        try:
            abstracts = [
                f"[{p.source_id}] {p.title} ({p.published or p.year}) — "
                f"Authors: {', '.join(p.authors[:4])}\nAbstract: {p.abstract[:900]}"
                for p in papers
            ]
            prompt = build_agent_prompt(
                "academic",
                "Research Query: {query}\n\nPapers:\n{papers}",
            )
            msg = (prompt | active_llm).invoke(
                {"query": query, "papers": "\n\n".join(abstracts)}
            )
            academic_summary = str(getattr(msg, "content", msg)).strip()
        except Exception as exc:
            logger.warning("Academic Agent LLM synthesis failed (%s).", exc)

    evidence_items: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for idx, paper in enumerate(papers):
        evidence_items.append(
            {
                "source_id": paper.source_id,
                "agent": "academic",
                "title": paper.title,
                "authors": paper.authors,
                "published": paper.published,
                "year": paper.year,
                "venue": paper.venue,
                "url": paper.url,
                "abstract": paper.abstract,
                "summary": (
                    academic_summary
                    if (idx == 0 and academic_summary)
                    else paper.abstract[:500]
                ),
            }
        )
        sources.append(
            {
                "source_id": paper.source_id,
                "title": paper.title,
                "authors": paper.authors,
                "published": paper.published,
                "year": paper.year,
                "url": paper.url,
                "venue": paper.venue,
                "type": "academic",
            }
        )

    return {
        "academic_evidence": evidence_items,
        "sources": sources,
        "agent_execution_results": [
            {
                "agent": "academic",
                "status": "completed",
                "papers_found": len(papers),
                "warnings": warnings,
            }
        ],
    }
