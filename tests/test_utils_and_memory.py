"""Tests for CostTracker telemetry and LangGraph checkpointer persistence."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from src.graph.nodes import AgentHandlers
from src.graph.state import create_initial_state
from src.graph.workflow import build_workflow
from src.memory.checkpointer import (
    get_memory_checkpointer,
    get_sqlite_checkpointer,
    list_thread_history,
    make_thread_config,
)
from src.utils.cost_tracker import CostTracker, extract_token_usage


def test_cost_tracker_and_token_extraction() -> None:
    msg = SimpleNamespace(
        usage_metadata={"input_tokens": 120, "output_tokens": 45, "total_tokens": 165}
    )
    assert extract_token_usage(msg) == {
        "prompt_tokens": 120,
        "completion_tokens": 45,
        "total_tokens": 165,
    }
    assert extract_token_usage(SimpleNamespace())["total_tokens"] is None

    tracker = CostTracker()
    with tracker.track("planner", provider="groq", model="llama-3.1-8b-instant") as ctx:
        ctx["response"] = msg
    summary = tracker.summary()
    assert summary["total_calls"] == 1
    assert summary["total_tokens"] == 165
    assert summary["by_agent"]["planner"]["tokens_reported"] is True


def test_sqlite_checkpointer_persists_workflow_history(tmp_path: Path) -> None:
    db_path = tmp_path / "test_checkpoints.sqlite"
    saver = get_sqlite_checkpointer(db_path)

    def _ok(name: str, bucket: str):
        return lambda _s: {
            bucket: [{"source_id": f"{name}_1", "summary": "Verified fact"}],
            "sources": [{"source_id": f"{name}_1", "title": "Src", "type": name}],
        }

    app = build_workflow(
        handlers=AgentHandlers(
            web=_ok("web", "web_evidence"),
            academic=_ok("academic", "academic_evidence"),
        ),
        checkpointer=saver,
    )
    config = make_thread_config("thread-001")
    result = app.invoke(create_initial_state("Test memory persistence"), config=config)
    assert result["completion_status"] == "completed"

    history = list_thread_history(saver, "thread-001")
    assert len(history) >= 1
    assert history[0]["user_query"] == "Test memory persistence"

    mem_saver = get_memory_checkpointer()
    assert mem_saver is not None
