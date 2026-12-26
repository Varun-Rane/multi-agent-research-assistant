"""Explicit, bounded public search diagnostics. No graph, database, credentials or LLM."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse

from ddgs.base import BaseSearchEngine
from ddgs.ddgs import DDGS
from ddgs.http_client import HttpClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.agents import specialists, verification  # noqa: E402
from src.agents.scope import research_scope  # noqa: E402
from src.tools import web_search as web  # noqa: E402


def diagnose(query, read=False):
    """Observe the installed DDGS client, without changing requests or result values."""
    stats = {"query": query, "http": [], "engines": {}, "ddgs": []}
    request, search, text = HttpClient.request, BaseSearchEngine.search, DDGS.text

    def observe_http(client, method, url, **kwargs):
        host = urlparse(url).hostname
        row = {"host": host}
        stats["http"].append(row)
        try:
            response = request(client, method, url, **kwargs)
            row["status"] = response.status_code
            if re.search(
                r"(?i)<title>[^<]*(captcha|challenge|are you human|access denied)"
                r"|verify you are human|unusual traffic",
                response.text,
            ):
                row["challenge_marker"] = True
            if "opensearch" in url and response.status_code == 200:
                try:
                    row["suggestions"] = len(json.loads(response.text)[1])
                except (ValueError, IndexError, KeyError, TypeError):
                    row["unexpected_format"] = True
            return response
        except Exception as error:
            row["error"] = type(error.__cause__ or error).__name__
            raise

    def observe_engine(engine, *args, **kwargs):
        try:
            rows = search(engine, *args, **kwargs)
            stats["engines"][engine.name] = len(rows or [])
            return rows
        except Exception as error:
            stats["engines"][engine.name] = type(error).__name__
            raise

    def observe_text(client, *args, **kwargs):
        row = {"backend": kwargs.get("backend", "auto")}
        stats["ddgs"].append(row)
        try:
            rows = text(client, *args, **kwargs)
            row["returned"] = len(rows)
            row["relative"] = sum(str(r.get("href", "")).startswith("/") for r in rows)
            return rows
        except Exception as error:
            row["error"] = type(error).__name__
            row["no_results"] = "no results" in str(error).lower()
            raise

    start = time.monotonic()
    with (
        patch.object(HttpClient, "request", observe_http),
        patch.object(BaseSearchEngine, "search", observe_engine),
        patch.object(DDGS, "text", observe_text),
    ):
        try:
            if read:
                subject = web._simple_query(query)
                state = {"user_query": query, "structured_query": research_scope(subject, ["web"])}
                with patch.dict(os.environ, WEB_SEARCH_MAX_RESULTS="1"):
                    result = specialists.search_web(state)
                state.update(result)
                event = result["agent_execution_results"][0]
                stats["attempts"] = event["search_attempts"]
                stats["sources"] = len(result["sources"])
                evidence = result["web_evidence"]
                stats["read"] = len(evidence)
                passages, candidates = verification._collect_passages(state, evidence)
                stats["relevant"] = sum(map(len, passages.values()))
                stats["claims"] = sum(bool(c.source_ids) for c in candidates)
                stats["chars"] = sum(len(row["content"]) for row in evidence)
                stats["examples"] = [
                    (r["title"], r["url"]) for r in result["sources"] if r["source_id"] in passages
                ][:2]
                if not stats["examples"] and result["sources"]:
                    stats["preview"] = [(r["title"], r["url"]) for r in result["sources"][:2]]
                stats["success"] = bool(
                    stats["examples"] and stats["claims"] and stats["chars"] >= 80
                )
            else:
                rows = web.search_duckduckgo(query, max_results=5, fetch_content=False)
                stats["attempts"] = rows.attempts
                stats["examples"] = [(r.title, r.url) for r in rows[:2]]
        except Exception as error:
            stats["failure"] = type(error).__name__
    stats["seconds"] = round(time.monotonic() - start, 2)
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="+")
    parser.add_argument(
        "--read", action="store_true", help="Fetch text and check passage eligibility"
    )
    args = parser.parse_args()
    if len(args.query) > 5:
        parser.error("Provide up to five public topics.")
    passed = True
    for i, q in enumerate(args.query):
        if i:
            time.sleep(2)
        stats = diagnose(q, args.read)
        if not stats.get("success", stats.get("examples")):
            passed = False
        if any(r.get("status") == 429 for r in stats["http"]) or any(
            a.get("error") in {"HTTP 429", "rate limited"} or a.get("page_rate_limited")
            for a in stats.get("attempts", [])
        ):
            print("Stopped after a provider rate limit.")
            passed = False
            break
    sys.exit(0 if passed else 1)
