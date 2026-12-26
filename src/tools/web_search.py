"""Replaceable web search and content extraction tools with credibility heuristics."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from collections import Counter
from datetime import UTC, datetime
from itertools import islice
from time import monotonic
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from src.metrics import keyword_coverage, search_terms

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": "MultiAgentResearchAssistant/0.1 "
    "(https://github.com/Varun-Rane/multi-agent-research-assistant; educational)"
}

_HIGH_TRUST_TLDS = (".gov", ".edu", ".ac.uk", ".gov.uk", ".gov.in", ".nic.in", ".ac.in")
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
    provider: str = "ddgs"
    title: str
    url: str
    snippet: str = ""
    content: str = ""
    domain: str = ""
    credibility_score: float = Field(default=0.5, ge=0.0, le=1.0)
    credibility_reasons: list[str] = Field(default_factory=list)
    retrieved_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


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

    if domain.endswith(_HIGH_TRUST_TLDS):
        score += 0.3
        reasons.append("Official government/academic TLD")
    elif any(domain == site or domain.endswith("." + site) for site in _TRUSTED_DOMAINS):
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


def clean_title(title: str, url: str = "") -> str:
    """Trim concatenated navigation headings and excessive length from search titles."""
    text = " ".join((title or "").split())
    if not text:
        return url or "Untitled source"
    # Drop trailing multi-site concatenations separated by ellipses or repeated pipes.
    if "..." in text or "…" in text:
        parts = [p.strip(" |-–—:") for p in re.split(r"\.{3,}|…", text) if p.strip(" |-–—:")]
        if parts:
            text = parts[0]
    if "|" in text:
        head = text.split("|", 1)[0].strip()
        if len(head) >= 12:
            text = head
    # Strip duplicated ALL-CAPS news prefixes stuck directly onto a mixed-case title.
    text = re.sub(r"^(?:[A-Z0-9&'.,-]+\s+){2,}[A-Z0-9&'.,-]+(?=[A-Z][a-z])", "", text).strip()
    if len(text) > 120:
        text = text[:117].rsplit(" ", 1)[0].rstrip(" ,.;:-") + "…"
    return text or url or "Untitled source"


def clean_url(url: str) -> str:
    """Ignore tracking parameters and fragments while keeping meaningful page parameters."""
    try:
        parts = urlparse(url)
        if (
            any(c.isspace() for c in parts.netloc)
            or parts.port == 0
            or parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username is not None
        ):
            return ""
    except ValueError:
        return ""
    params = [
        param
        for param in parts.query.split("&")
        if param and not param.lower().startswith(("utm_", "fbclid=", "gclid="))
    ]
    return parts._replace(netloc=parts.netloc.lower(), query="&".join(params), fragment="").geturl()


def page_passages(html: str, query: str, max_chars: int) -> str:
    """Keep original sentences from the main article, including matches far down the page."""
    soup = BeautifulSoup(html, "html.parser")
    for ref in soup.select("sup.reference"):
        ref.decompose()
    for tag in soup(
        [
            "head",
            "title",
            "script",
            "style",
            "noscript",
            "header",
            "footer",
            "nav",
            "aside",
            "form",
            "button",
            "h1",
        ]
    ):
        tag.decompose()
    for nav_el in soup.select(
        "[role='navigation'], [role='banner'], .breadcrumb, .breadcrumbs, .nav, .navbar, .sidebar"
    ):
        nav_el.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    for block in main.find_all(["p", "li", "h2", "h3", "br"]):
        block.insert_after("\n")
    text = re.sub(r" +([.,!?])", r"\1", main.get_text(" ", strip=False).strip())
    return select_passages(text, query, max_chars)


def select_passages(text: str, query: str, max_chars: int) -> str:
    """Prioritize original sentences matching the topic within the evidence budget."""
    sentences = dict.fromkeys(
        " ".join(line.split()) for line in re.split(r"(?<=[.!?])\s+|\n+", text) if line.strip()
    )
    if len(text) <= max_chars:
        return "\n".join(sentences)
    terms = search_terms(query)
    selected = []
    remaining = max_chars
    for line in sorted(sentences, key=lambda s: keyword_coverage(terms, s), reverse=True):
        if len(line) <= remaining:
            selected.append(line)
            remaining -= len(line) + 1
        if remaining <= 0:
            break
    return "\n".join(selected)


def pdf_passages(response: httpx.Response, query: str, max_chars: int) -> str:
    """Read text from the first 12 pages of a PDF up to 6 MiB, entirely in memory."""
    import pymupdf

    limit = 6 * 1024 * 1024
    data = bytearray()
    for chunk in response.iter_bytes(chunk_size=65536):
        if len(data) + len(chunk) > limit:
            return ""
        data.extend(chunk)
    if not data.startswith(b"%PDF-"):
        return ""
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        pages = []
        for page in islice(pdf, 12):
            for block in page.get_text("blocks")[:200]:
                text = " ".join(block[4].split())
                if len(text.split()) >= 6 and block[6] == 0:
                    pages.append(re.sub(r"(?<=\d\.)(?=[A-Z][a-z])", " ", text[:5000]))
    return select_passages("\n".join(pages), query, max_chars)


def fetch_page_text(
    url: str,
    *,
    query: str = "",
    timeout_seconds: float | None = None,
    max_chars: int = 3000,
    limited_hosts: set[str] | None = None,
) -> str:
    """Read a bounded part of a web page and select passages for verification."""
    url = clean_url(url)
    if not url or max_chars <= 0:
        return ""

    timeout = timeout_seconds or min(float(os.getenv("REQUEST_TIMEOUT_SECONDS", "10")), 10.0)
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            with client.stream("GET", url, headers=_HEADERS) as response:
                if response.status_code == 429 and limited_hosts is not None:
                    limited_hosts.add(urlparse(url).netloc)
                    return ""
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").lower()
                if "application/pdf" in content_type:
                    return pdf_passages(response, query, max_chars)
                if "html" not in content_type and "text/plain" not in content_type:
                    return ""
                # Limit parsing to about one million decoded characters per page.
                html = "".join(islice(response.iter_text(chunk_size=16_384), 64))
        if re.search(
            r"<title>[^<]*(?:captcha|challenge|are you human|access denied)|"
            r"verify you are human|unusual traffic",
            html,
            re.I,
        ):
            return ""
        return page_passages(html, query, max_chars)
    except Exception as exc:
        logger.debug("Page fetch failed (%s)", type(exc).__name__)
        return ""


class SearchResults(list[WebSearchResult]):
    """Keep the list interface and the diagnostics even if there are no links."""

    def __init__(self):
        super().__init__()
        self.attempts = []


def _mediawiki(query, count, timeout):
    """Full-text article discovery, independent of DDGS's title suggestions."""
    response = httpx.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 0,
            "gsrlimit": min(count, 5),
            "prop": "info",
            "inprop": "url",
        },
        headers=_HEADERS,
        timeout=timeout or 8,
    )
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        code = data["error"].get("code")
        return [], "rate limited" if code == "ratelimited" else "API error"
    pages = data.get("query", {}).get("pages", [])
    pages.sort(key=lambda p: p.get("index", 0))
    return [{"title": p.get("title"), "url": p.get("fullurl")} for p in pages], ""


def _discover(provider, query, count, timeout):
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException, TimeoutException

    try:
        if provider == "mediawiki":
            return _mediawiki(query, count, timeout)
        backends = {"ddgs": "auto", "ddgs-yahoo": "yahoo", "ddgs-wikipedia": "wikipedia"}
        if provider not in backends:
            return [], "unknown search provider"
        backend = backends[provider]
        with DDGS(timeout=timeout) if timeout else DDGS() as client:
            return list(client.text(query, max_results=count, backend=backend)), ""
    except (TimeoutException, httpx.TimeoutException):
        return [], "timeout"
    except httpx.HTTPStatusError as exc:
        return [], f"HTTP {exc.response.status_code}"
    except DDGSException as exc:
        message = str(exc).lower()
        if "429" in message or "ratelimit" in message:
            return [], "rate limited"
        return [], "no results" if "no results" in message else type(exc).__name__
    except (httpx.RequestError, ValueError, TypeError, AttributeError, KeyError) as exc:
        return [], type(exc).__name__


def _normalize(rows, provider, seen, attempt):
    rejected = Counter()
    results = []
    for item in rows:
        if not isinstance(item, dict):
            rejected["invalid row"] += 1
            continue
        attempt["parsed"] += 1
        url = clean_url(str(item.get("href") or item.get("url") or "").strip())
        if not url:
            rejected["invalid URL"] += 1
            continue
        if url in seen:
            rejected["duplicate"] += 1
            continue
        title = clean_title(str(item.get("title") or ""), url)
        score, reasons = score_source_credibility(url, title)
        if score < 0.35:
            rejected["low credibility"] += 1
            continue
        seen.add(url)
        results.append(
            WebSearchResult(
                source_id="web_" + hashlib.sha256(url.encode()).hexdigest()[:16],
                provider=provider,
                title=title,
                url=url,
                snippet=str(item.get("body") or item.get("snippet") or "").strip(),
                domain=urlparse(url).netloc.lower(),
                credibility_score=score,
                credibility_reasons=reasons,
            )
        )
    attempt.update(accepted=len(results), rejected=sum(rejected.values()), reasons=dict(rejected))
    return results


def _simple_query(query):
    """Remove planner qualifiers only, keeping user-specified dates and entities."""
    text = re.sub(r"^(?:what is |explain )", "", query, flags=re.I)
    text = re.sub(r"\s+(?:official overview|definition overview)$", "", text, flags=re.I)
    text = re.sub(r"\s+history origins$", " history", text, flags=re.I)
    return text.strip(' "?') or query


def search_duckduckgo(
    query: str,
    *,
    max_results=5,
    fetch_content=True,
    timeout_seconds=None,
    max_content_chars=2500,
    topic="",
) -> list[WebSearchResult]:
    """Run one primary search and a bounded fallback only if no usable page remains."""
    results = SearchResults()
    query = query.strip()
    if not query or max_results <= 0:
        return results
    max_results = min(max_results, 10)
    providers = list(
        dict.fromkeys(
            p.strip().lower()
            for p in os.getenv("WEB_SEARCH_PROVIDERS", "ddgs,mediawiki").split(",")
            if p.strip()
        )
    )[:2]
    if not providers:
        providers = ["ddgs", "mediawiki"]
    if topic and providers[0] == "ddgs" and "ddgs-yahoo" not in providers:
        providers.insert(1, "ddgs-yahoo")
    simple = topic or _simple_query(query)
    terms = search_terms(simple)
    focus = search_terms(query) - terms
    seen = set()
    limited_hosts = set()
    for index, provider in enumerate(providers):
        if (
            index
            and provider == "ddgs-yahoo"
            and (results or results.attempts[-1].get("error") == "rate limited")
        ):
            continue
        if provider == "mediawiki" and "en.wikipedia.org" in limited_hosts:
            break
        phrase = simple if provider == "mediawiki" or (index and provider == "ddgs") else query
        started = monotonic()
        rows, error = _discover(provider, phrase, max_results * 3, timeout_seconds)
        attempt = {
            "provider": provider,
            "query": phrase,
            "raw": len(rows),
            "parsed": 0,
            "read": 0,
            "usable": 0,
            "fetched": 0,
        }
        if error:
            attempt["error"] = error
        candidates = _normalize(rows, provider, seen, attempt)
        if topic or provider == "mediawiki":
            candidates.sort(
                key=lambda r: (
                    keyword_coverage(terms, f"{r.title} {r.snippet}"),
                    keyword_coverage(focus, f"{r.title} {r.snippet}"),
                    r.credibility_score,
                ),
                reverse=True,
            )
        if not fetch_content:
            results.extend(candidates[:max_results])
        else:
            for row in candidates[: max_results * 2]:
                if row.domain in limited_hosts:
                    continue
                row.content = fetch_page_text(
                    row.url,
                    query=simple,
                    timeout_seconds=timeout_seconds,
                    max_chars=max_content_chars,
                    limited_hosts=limited_hosts,
                )
                if row.domain in limited_hosts:
                    attempt["page_rate_limited"] = True
                results.append(row)
                attempt["fetched"] += 1
                if row.content.strip():
                    attempt["read"] += 1
                    # Route around navigation-only pages, without judging claim support here.
                    if len(row.content.split()) >= 4 and (
                        not terms or keyword_coverage(terms, row.content) > 0
                    ):
                        attempt["usable"] += 1
                    if attempt["usable"] >= max_results:
                        break
        attempt["seconds"] = round(monotonic() - started, 3)
        results.attempts.append(attempt)
        if attempt["usable"] or (not fetch_content and candidates):
            break
    results.sort(
        key=lambda r: (
            bool(r.content),
            keyword_coverage(terms, f"{r.title} {r.content or r.snippet}"),
            r.credibility_score,
        ),
        reverse=True,
    )
    return results
