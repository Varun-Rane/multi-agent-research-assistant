"""Replaceable web search and content extraction tools with credibility heuristics."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Protocol
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from src.utils.logging_config import get_logger

logger = get_logger("tools.web_search")

_HIGH_TRUST_TLDS = (".gov", ".edu", ".ac.uk", ".gov.uk")
_TRUSTED_DOMAINS = (
    "arxiv.org",
    "nature.com",
    "science.org",
    "ieee.org",
    "acm.org",
    "nih.gov",
    "who.int",
    "python.org",
    "pytorch.org",
    "huggingface.co",
    "github.com",
    "wikipedia.org",
)
_LOW_SIGNAL_DOMAINS = ("pinterest.", "quora.com", "tiktok.com")


class WebSearchResult(BaseModel):
    """Normalized web research evidence item."""

    source_id: str
    title: str
    url: str
    snippet: str = ""
    content: str = ""
    domain: str = ""
    credibility_score: float = Field(default=0.5, ge=0.0, le=1.0)
    credibility_reasons: list[str] = Field(default_factory=list)
    retrieved_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class WebSearchProvider(Protocol):
    """Protocol allowing web search backends to be swapped cleanly."""

    def search(self, query: str, *, max_results: int = 5) -> list[WebSearchResult]:
        ...


def score_source_credibility(url: str, title: str = "") -> tuple[float, list[str]]:
    """Compute a transparent, heuristic credibility score in ``[0.0, 1.0]``."""
    parsed = urlparse(url)
    domain = parsed.netloc.lower()
    score = 0.5
    reasons: list[str] = []

    if parsed.scheme == "https":
        score += 0.1
        reasons.append("HTTPS transport")
    else:
        score -= 0.1
        reasons.append("Non-HTTPS URL")

    if any(domain.endswith(tld) for tld in _HIGH_TRUST_TLDS):
        score += 0.3
        reasons.append("Official government/academic TLD")
    elif any(trusted in domain for trusted in _TRUSTED_DOMAINS):
        score += 0.25
        reasons.append("Recognized technical/reference domain")
    elif any(low in domain for low in _LOW_SIGNAL_DOMAINS):
        score -= 0.2
        reasons.append("User-generated or low-signal forum domain")

    if not title.strip():
        score -= 0.1
        reasons.append("Missing page title")

    bounded = round(max(0.0, min(1.0, score)), 2)
    return bounded, reasons


def fetch_page_text(
    url: str,
    *,
    timeout_seconds: float | None = None,
    max_chars: int = 3000,
) -> str:
    """Fetch and extract clean visible text from an HTTP/HTTPS URL."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return ""

    timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else float(os.getenv("REQUEST_TIMEOUT_SECONDS", "15"))
    )
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(
                url,
                headers={"User-Agent": "MultiAgentResearchAssistant/0.1 (+educational)"},
            )
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "").lower()
            if "html" not in content_type and "text" not in content_type:
                return ""
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
                tag.decompose()
            text = " ".join(soup.get_text(separator=" ").split())
            return text[:max_chars]
    except Exception as exc:
        logger.debug("Page fetch failed for %s: %s", url, exc)
        return ""


class DuckDuckGoWebSearchProvider:
    """Free-tier DuckDuckGo search adapter with optional page extraction."""

    def __init__(
        self,
        *,
        fetch_content: bool = True,
        timeout_seconds: float | None = None,
        max_content_chars: int = 2500,
    ) -> None:
        self.fetch_content = fetch_content
        self.timeout_seconds = timeout_seconds
        self.max_content_chars = max_content_chars

    def search(self, query: str, *, max_results: int = 5) -> list[WebSearchResult]:
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException

        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        raw_results: list[dict[str, str]] = []
        try:
            with DDGS() as ddgs:
                for item in ddgs.text(cleaned_query, max_results=max_results):
                    if isinstance(item, dict):
                        raw_results.append(item)
        except DDGSException as exc:
            if "no results" in str(exc).lower():
                logger.info("Web search returned no results for query %r.", cleaned_query)
                return []
            raise

        results: list[WebSearchResult] = []
        for idx, item in enumerate(raw_results, start=1):
            url = str(item.get("href") or item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            snippet = str(item.get("body") or item.get("snippet") or "").strip()
            if not url:
                continue

            domain = urlparse(url).netloc.lower()
            score, reasons = score_source_credibility(url, title)
            content = (
                fetch_page_text(
                    url,
                    timeout_seconds=self.timeout_seconds,
                    max_chars=self.max_content_chars,
                )
                if self.fetch_content
                else ""
            )

            results.append(
                WebSearchResult(
                    source_id=f"web_{idx}_{abs(hash(url)) % 10000}",
                    title=title or url,
                    url=url,
                    snippet=snippet,
                    content=content or snippet,
                    domain=domain,
                    credibility_score=score,
                    credibility_reasons=reasons,
                )
            )
        return results
