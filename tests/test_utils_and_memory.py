"""Tests for CostTracker telemetry and LangGraph checkpointer persistence."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from langgraph.types import Command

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
        return lambda state: {
            bucket: [{"source_id": f"{name}_1", "content": state["user_query"]}],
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
    assert result["completion_status"] == "degraded"
    assert len(result["verified_claims"]) == 2

    history = list_thread_history(saver, "thread-001")
    assert len(history) >= 1
    assert history[0]["user_query"] == "Test memory persistence"

    saver.conn.close()
    mem_saver = get_memory_checkpointer()
    assert mem_saver is not None


def test_new_queries_clear_reducers_even_on_same_sqlite_thread(tmp_path):
    saver = get_sqlite_checkpointer(tmp_path / "history.sqlite")
    config = make_thread_config("shared")
    keys = ("web_evidence", "rag_evidence", "academic_evidence", "data_analysis_results")

    def collect(state):
        if state["user_query"] == "New topic":
            return {}
        item = {"source_id": "old", "content": "Prior topic findings."}
        return {
            **{key: [item] for key in keys},
            "sources": [{"source_id": "old", "title": "Prior topic"}],
            "errors": [{"agent": "old_agent"}],
            "agent_execution_results": [{"agent": "old_agent", "status": "failed"}],
        }

    graph = build_workflow(
        handlers=AgentHandlers(web=collect, academic=lambda _: {}), checkpointer=saver
    )
    try:
        seed = create_initial_state("Prior topic", max_iterations=1)
        for _ in range(2):
            prior = graph.invoke(seed, config)
            assert prior["verified_claims"]
            assert all(len(prior[key]) == 1 for key in keys)
        history = [{"role": "user", "content": "An intentional history entry"}]
        new = create_initial_state("New topic", conversation_history=history, max_iterations=1)
        list(graph.stream(new, config=config, stream_mode="updates"))
        result = graph.get_state(config).values
        assert all(result[key] == [] for key in (*keys, "errors", "sources", "verified_claims"))
        assert result["conversation_history"] == history
        assert not any(e["agent"] == "old_agent" for e in result["agent_execution_results"])
        assert "Prior topic" not in result["final_answer"]
        assert any(
            s["user_query"] == "Prior topic"
            for s in list_thread_history(saver, "shared", limit=100)
        )
    finally:
        saver.conn.close()


def test_clarification_resume_does_not_reset_the_current_run():
    config = make_thread_config("clarification")
    app = build_workflow(
        handlers=AgentHandlers(web=lambda _: {}, academic=lambda _: {}),
        checkpointer=get_memory_checkpointer(),
    )
    paused = app.invoke(
        create_initial_state("RAG", max_iterations=1, requires_human_approval=True), config
    )
    assert paused["__interrupt__"]
    assert len(paused["agent_execution_results"]) == 1
    final = app.invoke(Command(resume="Compare retrieval methods"), config)
    assert final["human_approved"]
    assert "Compare retrieval methods" in final["user_query"]
    events = final["agent_execution_results"]
    assert sum(e["agent"] == "query_understanding" for e in events) == 2
