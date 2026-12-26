"""Provider failures and normalization, with no outbound requests."""

from contextlib import nullcontext

import ddgs
import httpx
import pytest
from ddgs.exceptions import DDGSException, TimeoutException

from src.agents import specialists
from src.tools import web_search as web


@pytest.fixture
def providers(monkeypatch):
    calls = []
    monkeypatch.setenv("WEB_SEARCH_PROVIDERS", "ddgs,mediawiki")

    def search(query, **kwargs):
        calls.append(("ddgs", query))
        if isinstance(search.rows, Exception):
            raise search.rows
        return search.rows

    search.rows = []
    search.text = search
    monkeypatch.setattr(ddgs, "DDGS", lambda **kwargs: nullcontext(search))

    def api(url, params, **kwargs):
        calls.append(("mediawiki", params["gsrsearch"]))
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={
                "query": {
                    "pages": [
                        {"title": "Example", "fullurl": "https://example.org/doc"},
                        {"title": "Other", "fullurl": "https://example.org/other"},
                    ]
                }
            },
        )

    monkeypatch.setattr(web.httpx, "get", api)

    def fetch(url, **kwargs):
        calls.append(("fetch", url))
        return "Example University was founded in the nineteenth century."

    monkeypatch.setattr(web, "fetch_page_text", fetch)
    return search, calls


@pytest.mark.parametrize(
    "rows",
    [
        [],
        DDGSException("No results found."),
        TimeoutException("timeout"),
        DDGSException("HTTP 429"),
        [{"href": "/redirect"}, None],
    ],
)
def test_recover_simpler_query_with_provenance(providers, rows):
    search, calls = providers
    search.rows = rows
    out = web.search_duckduckgo("Example University official overview", max_results=1)
    assert calls == [
        ("ddgs", "Example University official overview"),
        ("mediawiki", "Example University"),
        ("fetch", "https://example.org/doc"),
    ]
    assert len(out) == 1 and out[0].provider == "mediawiki" and out[0].content
    assert out.attempts[1]["read"] == 1
    if isinstance(rows, Exception):
        assert out.attempts[0]["error"]
    elif rows:
        assert out.attempts[0]["rejected"] == 2


def test_no_redundant_search_and_safe_normalization(providers):
    search, calls = providers
    search.rows = [
        {"href": "https://example.org/doc?utm_source=test"},
        {"url": "https://EXAMPLE.org/doc#section"},
        {"url": "javascript:alert(1)"},
    ]
    out = web.search_duckduckgo("Example University")
    assert len(calls) == 2 and out[0].provider == "ddgs"
    assert out.attempts[0]["reasons"] == {"duplicate": 1, "invalid URL": 1}


def test_unreadable_primary_deduplicates_across_providers(monkeypatch, providers):
    search, calls = providers
    search.rows = [{"href": "https://example.org/doc#intro", "body": "Unverified snippet"}]

    def fetch(url, **kwargs):
        calls.append(("fetch", url))
        return "" if url.endswith("/doc") else "Example University offers courses."

    monkeypatch.setattr(web, "fetch_page_text", fetch)
    out = specialists.search_web({"user_query": "Example University"})
    assert calls.count(("fetch", "https://example.org/doc")) == 1
    assert {r["url"]: r["provider"] for r in out["sources"]} == {
        "https://example.org/doc": "ddgs",
        "https://example.org/other": "mediawiki",
    }
    assert len(out["web_evidence"]) == 1 and "snippet" not in str(out["web_evidence"])
    attempts = out["agent_execution_results"][0]["search_attempts"]
    assert attempts[0]["read"] == 0 and attempts[1]["reasons"] == {"duplicate": 1}


def test_irrelevant_page_does_not_prevent_independent_fallback(monkeypatch, providers):
    search, _ = providers
    search.rows = [{"href": "https://example.net/other"}]

    def read(url, **kwargs):
        if "example.net" in url:
            return "Select your preferred country from this menu."
        return "Example University is a public institution."

    monkeypatch.setattr(web, "fetch_page_text", read)
    out = web.search_duckduckgo("Example University official overview", max_results=1)
    assert out[0].provider == "mediawiki" and out.attempts[0]["usable"] == 0
    assert web._simple_query("Example University history origins") == "Example University history"


def test_unavailable_and_rate_limited_are_explicit(monkeypatch, providers):
    monkeypatch.setenv("WEB_SEARCH_PROVIDERS", "missing,mediawiki")

    def limited(url, **kwargs):
        return httpx.Response(429, request=httpx.Request("GET", url))

    monkeypatch.setattr(web.httpx, "get", limited)
    out = specialists.search_web({"user_query": "Public topic"})
    event = out["agent_execution_results"][0]
    assert event["status"] == "degraded" and not out["sources"]
    assert "unknown search provider" in event["reason"] and "HTTP 429" in event["reason"]
    assert len(event["search_attempts"]) == 2


def test_page_rate_limit_stops_same_host(monkeypatch, providers):
    search, calls = providers
    search.rows = [{"href": "https://example.org/doc"}, {"href": "https://example.org/more"}]

    def limited(url, limited_hosts, **kwargs):
        calls.append(("fetch", url))
        limited_hosts.add("example.org")
        return ""

    monkeypatch.setattr(web, "fetch_page_text", limited)
    out = web.search_duckduckgo("Example University")
    assert len([key for key, _ in calls if key == "fetch"]) == 1
    assert out.attempts[0]["page_rate_limited"]
