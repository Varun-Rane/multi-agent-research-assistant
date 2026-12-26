"""Answer grounding, citation integrity, and quality evaluation metrics."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from src.state import ResearchState

_CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9_.:-]+)\]")


def search_terms(text: str) -> set[str]:
    """Keep identifiers such as 7B and AI when ranking sources."""
    words = set(re.findall(r"[^\W_]+", text.casefold()))
    return words - {"a", "an", "and", "for", "in", "is", "of", "on", "the", "to", "was", "what"}


def keyword_coverage(terms: set[str], text: str) -> float:
    """Fraction of distinct query words present in a search result."""
    return len(terms & search_terms(text)) / len(terms) if terms else 0.0


def extract_inline_citations(report_text: str) -> list[str]:
    """Extract ordered unique citation IDs formatted like ``[source_id]``."""
    return list(dict.fromkeys(_CITATION_PATTERN.findall(report_text or "")))


def compute_citation_validity(
    report_text: str,
    valid_source_ids: set[str],
) -> dict[str, Any]:
    """Measure how many inline citations match registered sources."""
    cited = extract_inline_citations(report_text)
    valid = [cid for cid in cited if cid in valid_source_ids]
    dangling = [cid for cid in cited if cid not in valid_source_ids]
    return {
        "cited_ids": cited,
        "valid_citations": valid,
        "dangling_citations": dangling,
        "citation_precision": round(len(valid) / len(cited), 4) if cited else 0.0,
    }


def compute_grounding_coverage(
    verified_claims: list[dict[str, Any]],
    unsupported_claims: list[dict[str, Any]],
) -> float:
    """Compute fraction of extracted claims supported or partially supported by sources."""
    total = len(verified_claims) + len(unsupported_claims)
    if total == 0:
        return 0.0

    weighted = sum(
        0.5 if str(c.get("status")) == "partially_supported" else 1.0 for c in verified_claims
    )
    return round(weighted / total, 4)


def evaluate_research_run(state: ResearchState) -> dict[str, Any]:
    """Evaluate a completed ``ResearchState`` for grounding and citation fidelity."""
    sources = state.get("sources") or []
    valid_ids = {str(s.get("source_id")) for s in sources if s.get("source_id")}
    verified = state.get("verified_claims") or []
    unsupported = state.get("unsupported_claims") or []
    contradictions = state.get("contradictions") or []
    final_answer = state.get("final_answer") or ""

    citation_stats = compute_citation_validity(final_answer, valid_ids)
    grounding_score = compute_grounding_coverage(verified, unsupported)

    return {
        "grounding_score": grounding_score,
        "citation_precision": citation_stats["citation_precision"],
        "valid_citations": citation_stats["valid_citations"],
        "dangling_citations": citation_stats["dangling_citations"],
        "verified_claims_count": len(verified),
        "unsupported_claims_count": len(unsupported),
        "contradictions_count": len(contradictions),
        "sources_count": len(sources),
        "report_word_count": len(final_answer.split()),
    }


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Fraction of top-k retrieved items that are relevant."""
    if k <= 0:
        raise ValueError("k must be positive.")
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant_ids)
    return round(hits / len(top_k), 4)


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Fraction of relevant items found within the top-k retrieved items."""
    if k <= 0:
        raise ValueError("k must be positive.")
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    hits = len(top_k & relevant_ids)
    return round(hits / len(relevant_ids), 4)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
) -> float:
    """Reciprocal rank of the first relevant item (0.0 if none found)."""
    for idx, item in enumerate(retrieved_ids, start=1):
        if item in relevant_ids:
            return round(1.0 / idx, 4)
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at rank ``k`` for binary relevance."""
    if k <= 0:
        raise ValueError("k must be positive.")
    top_k = retrieved_ids[:k]
    if not top_k or not relevant_ids:
        return 0.0

    dcg = sum(
        1.0 / math.log2(idx + 1) for idx, item in enumerate(top_k, start=1) if item in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def evaluate_retrieval_batch(
    cases: Sequence[tuple[Sequence[str], set[str]]],
    *,
    k: int = 5,
) -> dict[str, float]:
    """Compute macro-averaged Precision@K, Recall@K, MRR, and NDCG@K across queries."""
    totals = {"precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
    if not cases:
        return totals
    for retrieved, relevant in cases:
        totals["precision_at_k"] += precision_at_k(retrieved, relevant, k)
        totals["recall_at_k"] += recall_at_k(retrieved, relevant, k)
        totals["mrr"] += reciprocal_rank(retrieved, relevant)
        totals["ndcg_at_k"] += ndcg_at_k(retrieved, relevant, k)
    return {metric: round(value / len(cases), 4) for metric, value in totals.items()}


@dataclass(frozen=True)
class UsageRecord:
    """Single LLM or agent execution telemetry record."""

    agent: str
    latency_ms: float
    provider: str | None = None
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


def extract_token_usage(response: Any) -> dict[str, int | None]:
    """Read the counts reported by LangChain or by the provider."""
    usage = getattr(response, "usage_metadata", None)
    if not isinstance(usage, dict):
        meta = getattr(response, "response_metadata", None) or {}
        usage = meta.get("token_usage") or meta.get("usage") or {}
    prompt = usage.get("input_tokens", usage.get("prompt_tokens"))
    completion = usage.get("output_tokens", usage.get("completion_tokens"))
    total = usage.get("total_tokens")
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


class CostTracker:
    """Accumulates latency and provider-reported token usage across a run."""

    def __init__(self) -> None:
        self._records: list[UsageRecord] = []

    @property
    def records(self) -> list[UsageRecord]:
        return list(self._records)

    def record(
        self,
        *,
        agent: str,
        latency_ms: float,
        response: Any = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> UsageRecord:
        """Record an agent or LLM invocation."""
        tokens = extract_token_usage(response)
        entry = UsageRecord(
            agent=agent,
            latency_ms=round(latency_ms, 2),
            provider=provider,
            model=model,
            prompt_tokens=tokens["prompt_tokens"],
            completion_tokens=tokens["completion_tokens"],
            total_tokens=tokens["total_tokens"],
        )
        self._records.append(entry)
        return entry

    @contextmanager
    def track(
        self,
        agent: str,
        *,
        provider: str | None = None,
        model: str | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Context manager measuring wall-clock execution latency in milliseconds."""
        holder: dict[str, Any] = {"response": None}
        start = time.perf_counter()
        try:
            yield holder
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self.record(
                agent=agent,
                latency_ms=elapsed_ms,
                response=holder.get("response"),
                provider=provider,
                model=model,
            )

    def summary(self) -> dict[str, Any]:
        """Return aggregate telemetry totals and per-agent breakdowns."""
        total_latency = sum(r.latency_ms for r in self._records)
        reported_tokens = [r.total_tokens for r in self._records if r.total_tokens is not None]
        by_agent: dict[str, dict[str, Any]] = {}
        for rec in self._records:
            bucket = by_agent.setdefault(
                rec.agent,
                {"calls": 0, "latency_ms": 0.0, "total_tokens": 0, "tokens_reported": False},
            )
            bucket["calls"] += 1
            bucket["latency_ms"] = round(bucket["latency_ms"] + rec.latency_ms, 2)
            if rec.total_tokens is not None:
                bucket["total_tokens"] += rec.total_tokens
                bucket["tokens_reported"] = True

        return {
            "total_calls": len(self._records),
            "total_latency_ms": round(total_latency, 2),
            "total_tokens": sum(reported_tokens) if reported_tokens else None,
            "by_agent": by_agent,
        }
