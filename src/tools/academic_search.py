"""Academic literature search adapters for arXiv and Semantic Scholar."""

from __future__ import annotations

import os
from typing import Protocol

import httpx
from pydantic import BaseModel, Field

from src.utils.logging_config import get_logger

logger = get_logger("tools.academic_search")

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


class AcademicSearchProvider(Protocol):
    """Protocol for academic literature search backends."""

    def search(self, query: str, *, max_results: int = 5) -> list[AcademicPaper]:
        ...


class ArxivSearchProvider:
    """Search adapter for the free arXiv API."""

    def search(self, query: str, *, max_results: int = 5) -> list[AcademicPaper]:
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


class SemanticScholarSearchProvider:
    """Search adapter for Semantic Scholar Graph API (works without key at free tier)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else float(os.getenv("REQUEST_TIMEOUT_SECONDS", "15"))
        )

    def search(self, query: str, *, max_results: int = 5) -> list[AcademicPaper]:
        cleaned = query.strip()
        if not cleaned:
            return []

        headers: dict[str, str] = {}
        if self.api_key.strip():
            headers["x-api-key"] = self.api_key.strip()

        params = {
            "query": cleaned,
            "limit": min(max_results, 20),
            "fields": "paperId,title,abstract,authors,year,publicationDate,venue,url,citationCount",
        }

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.get(SEMANTIC_SCHOLAR_SEARCH_URL, params=params, headers=headers)
            resp.raise_for_status()
            payload = resp.json()

        papers: list[AcademicPaper] = []
        for idx, item in enumerate(payload.get("data", []), start=1):
            paper_id = str(item.get("paperId") or idx)
            authors = [
                str(a.get("name", "")).strip()
                for a in (item.get("authors") or [])
                if a.get("name")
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


class CombinedAcademicSearch:
    """Queries multiple academic providers and deduplicates by normalized title."""

    def __init__(self, providers: list[AcademicSearchProvider] | None = None) -> None:
        self.providers: list[AcademicSearchProvider] = providers or [
            ArxivSearchProvider(),
            SemanticScholarSearchProvider(),
        ]

    def search(self, query: str, *, max_results: int = 5) -> tuple[list[AcademicPaper], list[str]]:
        papers: list[AcademicPaper] = []
        seen_titles: set[str] = set()
        warnings: list[str] = []

        for provider in self.providers:
            try:
                batch = provider.search(query, max_results=max_results)
            except Exception as exc:
                msg = f"{type(provider).__name__} failed: {exc}"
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
