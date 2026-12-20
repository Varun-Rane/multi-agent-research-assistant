"""Academic literature search adapters for arXiv and Semantic Scholar."""

from __future__ import annotations

import logging
import os

import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

SEMANTIC_SCHOLAR_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"


class AcademicPaper(BaseModel):
    """Normalized academic publication metadata."""

    source_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    published: str = ""
    year: int | None = None
    abstract: str = ""
    url: str = ""
    pdf_url: str = ""
    venue: str = ""
    citation_count: int | None = None
    provider: str = "arxiv"


def search_arxiv(query: str, *, max_results=5) -> list[AcademicPaper]:
    import arxiv

    cleaned = query.strip()
    if not cleaned:
        return []

    client = arxiv.Client(page_size=max_results, delay_seconds=1.0, num_retries=2)
    search = arxiv.Search(
        query=cleaned,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    papers: list[AcademicPaper] = []
    for idx, result in enumerate(client.results(search), start=1):
        pub_date = result.published.date().isoformat() if result.published else ""
        year = result.published.year if result.published else None
        short_id = result.get_short_id()
        papers.append(
            AcademicPaper(
                source_id=f"arxiv_{short_id or idx}",
                title=" ".join(result.title.split()),
                authors=[a.name for a in result.authors],
                published=pub_date,
                year=year,
                abstract=" ".join(result.summary.split()),
                url=result.entry_id,
                pdf_url=result.pdf_url or "",
                venue="arXiv",
                provider="arxiv",
            )
        )
    return papers


def search_semantic_scholar(query: str, *, max_results=5) -> list[AcademicPaper]:
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    timeout = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "15"))
    cleaned = query.strip()
    if not cleaned:
        return []

    headers: dict[str, str] = {}
    if api_key:
        headers["x-api-key"] = api_key

    params = {
        "query": cleaned,
        "limit": min(max_results, 20),
        "fields": "paperId,title,abstract,authors,year,publicationDate,venue,url,citationCount",
    }

    with httpx.Client(timeout=timeout) as client:
        resp = client.get(SEMANTIC_SCHOLAR_SEARCH_URL, params=params, headers=headers)
        resp.raise_for_status()
        payload = resp.json()

    papers: list[AcademicPaper] = []
    for idx, item in enumerate(payload.get("data", []), start=1):
        paper_id = str(item.get("paperId") or idx)
        authors = [
            str(a.get("name", "")).strip() for a in (item.get("authors") or []) if a.get("name")
        ]
        papers.append(
            AcademicPaper(
                source_id=f"s2_{paper_id[:12]}",
                title=str(item.get("title") or "").strip(),
                authors=authors,
                published=str(item.get("publicationDate") or item.get("year") or ""),
                year=item.get("year"),
                abstract=str(item.get("abstract") or "").strip(),
                url=str(item.get("url") or ""),
                venue=str(item.get("venue") or "Semantic Scholar"),
                citation_count=item.get("citationCount"),
                provider="semantic_scholar",
            )
        )
    return papers


def search_academic(query: str, *, max_results=5) -> tuple[list[AcademicPaper], list[str]]:
    """Keep results from either provider if the other fails."""
    papers: list[AcademicPaper] = []
    seen_titles: set[str] = set()
    warnings: list[str] = []

    for provider in (search_arxiv, search_semantic_scholar):
        try:
            batch = provider(query, max_results=max_results)
        except Exception as exc:
            msg = f"{provider.__name__} failed ({type(exc).__name__})."
            logger.warning(msg)
            warnings.append(msg)
            continue

        for paper in batch:
            norm_title = " ".join(paper.title.lower().split())
            if not norm_title or norm_title in seen_titles:
                continue
            seen_titles.add(norm_title)
            papers.append(paper)

    return papers[: max_results * 2], warnings
