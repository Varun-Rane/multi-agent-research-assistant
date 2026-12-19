"""Agent 5: Web Research Agent."""

from __future__ import annotations

import os
from typing import Any

from src.graph.state import ResearchState
from src.llm.model import LLMProviderError, get_llm_with_fallback
from src.llm.prompts import build_agent_prompt
from src.tools.web_search import DuckDuckGoWebSearchProvider, WebSearchProvider
from src.utils.logging_config import get_logger

logger = get_logger("agents.web_research_agent")


def _task_query_for(state: ResearchState) -> str:
    for task in state.get("research_plan") or []:
        if task.get("agent") == "web" and task.get("description"):
            return str(task["description"])
    return state.get("user_query", "")


def run(
    state: ResearchState,
    *,
    search_provider: WebSearchProvider | None = None,
    llm: Any = None,
    min_credibility: float = 0.35,
) -> dict[str, Any]:
    """Search the web, filter low-signal results, and return sourced evidence."""
    query = _task_query_for(state)
    max_results = int(os.getenv("WEB_SEARCH_MAX_RESULTS", "5"))
    provider = search_provider or DuckDuckGoWebSearchProvider()

    raw_results = provider.search(query, max_results=max_results)
    filtered = [r for r in raw_results if r.credibility_score >= min_credibility]

    if not filtered:
        return {
            "web_evidence": [],
            "agent_execution_results": [
                {
                    "agent": "web",
                    "status": "completed",
                    "results_found": len(raw_results),
                    "results_kept": 0,
                }
            ],
        }

    synthesized_notes = ""
    active_llm = llm
    if active_llm is None:
        try:
            active_llm = get_llm_with_fallback(tier="fast", temperature=0.1)
        except LLMProviderError:
            active_llm = None

    if active_llm is not None:
        try:
            formatted = [
                f"[{r.source_id}] {r.title} ({r.url})\n{r.content[:800]}"
                for r in filtered
            ]
            prompt = build_agent_prompt(
                "web",
                "Research Query: {query}\n\nWeb Sources:\n{sources}",
            )
            msg = (prompt | active_llm).invoke(
                {"query": query, "sources": "\n\n".join(formatted)}
            )
            synthesized_notes = str(getattr(msg, "content", msg)).strip()
        except Exception as exc:
            logger.warning("Web Agent LLM synthesis failed (%s).", exc)

    evidence_items: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for idx, res in enumerate(filtered):
        evidence_items.append(
            {
                "source_id": res.source_id,
                "agent": "web",
                "title": res.title,
                "url": res.url,
                "domain": res.domain,
                "credibility_score": res.credibility_score,
                "summary": (
                    synthesized_notes
                    if (idx == 0 and synthesized_notes)
                    else (res.snippet or res.content[:400])
                ),
                "content": res.content,
            }
        )
        sources.append(
            {
                "source_id": res.source_id,
                "title": res.title,
                "url": res.url,
                "domain": res.domain,
                "credibility_score": res.credibility_score,
                "retrieved_at": res.retrieved_at,
                "type": "web",
            }
        )

    return {
        "web_evidence": evidence_items,
        "sources": sources,
        "agent_execution_results": [
            {
                "agent": "web",
                "status": "completed",
                "results_found": len(raw_results),
                "results_kept": len(filtered),
            }
        ],
    }
