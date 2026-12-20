"""Token usage and execution latency tracking utilities."""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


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
    """Extract provider-reported token counts from a LangChain AIMessage if present.

    Returns ``None`` values when the provider or mock did not report token usage
    rather than fabricating estimates.
    """
    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        prompt = usage_meta.get("input_tokens")
        completion = usage_meta.get("output_tokens")
        total = usage_meta.get("total_tokens")
        if total is None and prompt is not None and completion is not None:
            total = prompt + completion
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
        }

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(token_usage, dict):
            prompt = token_usage.get("prompt_tokens")
            completion = token_usage.get("completion_tokens")
            total = token_usage.get("total_tokens")
            return {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": total,
            }

    return {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}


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
        tokens = (
            extract_token_usage(response)
            if response is not None
            else {
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
            }
        )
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
