"""Unit and integration tests for LangGraph ResearchState, routing, and workflow."""

from __future__ import annotations

import pytest
from langgraph.types import Send

from src.state import create_initial_state, merge_sources
from src.workflow import (
    build_workflow,
    route_after_query_understanding,
    route_after_verification,
    route_from_supervisor,
)


def _stub_specialist(agent_key: str, bucket: str):
    def _fn(state):
        sid = f"mock_{agent_key}_1"
        return {
            bucket: [
                {
                    "source_id": sid,
                    "agent": agent_key,
                    "content": f"Test passage about {state['user_query']}",
                    "summary": f"Mock {agent_key} finding for {state.get('user_query')}",
                }
            ],
            "sources": [{"source_id": sid, "title": f"Mock {agent_key}", "type": agent_key}],
            "agent_execution_results": [{"agent": agent_key, "status": "completed"}],
        }

    return _fn


def _mock_handlers(**overrides) -> dict:
    defaults = {
        "knowledge": _stub_specialist("knowledge", "rag_evidence"),
        "web": _stub_specialist("web", "web_evidence"),
        "academic": _stub_specialist("academic", "academic_evidence"),
        "data_analysis": _stub_specialist("data_analysis", "data_analysis_results"),
    }
    return {**defaults, **overrides}


def test_create_initial_state_validates_bounds() -> None:
    state = create_initial_state("  Compare RAG vs Fine-tuning  ", max_iterations=2)
    assert state["user_query"] == "Compare RAG vs Fine-tuning"
    assert state["max_iterations"] == 2
    assert state["research_iteration"] == 0

    with pytest.raises(ValueError, match="max_iterations"):
        create_initial_state("Query", max_iterations=0)


def test_merge_sources_deduplicates_preserving_order() -> None:
    existing = [
        {"source_id": "s1", "title": "Paper A"},
        {"url": "https://example.com/a", "page": 1, "title": "Page 1"},
    ]
    incoming = [
        {"source_id": "s1", "title": "Paper A duplicate"},
        {"url": "https://example.com/a", "page": 1, "title": "Page 1 duplicate"},
        {"source_id": "s2", "title": "Paper B"},
    ]
    merged = merge_sources(existing, incoming)
    assert [m.get("source_id") or m.get("title") for m in merged] == [
        "s1",
        "Page 1",
        "s2",
    ]


def test_routing_functions() -> None:
    state = create_initial_state("Test query")
    assert route_after_query_understanding(state) == "research_planner"

    state["needs_clarification"] = True
    assert route_after_query_understanding(state) == "clarification_gate"

    state["selected_agents"] = ["web", "academic", "unknown_agent", "web"]
    sends = route_from_supervisor(state)
    assert isinstance(sends, list)
    assert [s.node for s in sends if isinstance(s, Send)] == [
        "web_research_agent",
        "academic_agent",
    ]

    state["selected_agents"] = []
    assert route_from_supervisor(state) == "evidence_collector"


def test_route_after_verification_enforces_max_iterations() -> None:
    state = create_initial_state("Test", max_iterations=2)
    state["current_route"] = "needs_more_research"
    state["research_iteration"] = 1
    assert route_after_verification(state) == "critic_agent"

    state["research_iteration"] = 2
    assert route_after_verification(state) == "report_agent"


def test_workflow_end_to_end_parallel_dispatch_with_docs_and_tables() -> None:
    app = build_workflow(handlers=_mock_handlers())
    initial = create_initial_state(
        "Evaluate transformer latency vs accuracy",
        uploaded_documents=[
            {"file_name": "notes.pdf", "file_type": "pdf"},
            {"file_name": "benchmarks.csv", "file_type": "csv"},
        ],
    )
    final_state = app.invoke(initial)

    assert final_state["completion_status"] == "degraded"
    assert len(final_state["rag_evidence"]) == 1
    assert len(final_state["web_evidence"]) == 1
    assert len(final_state["academic_evidence"]) == 1
    assert len(final_state["data_analysis_results"]) == 1
    assert len(final_state["sources"]) == len(final_state["verified_claims"]) == 4
    assert "# Research Report:" in final_state["final_answer"]


def test_workflow_bounded_critic_loop_terminates() -> None:
    critic_calls = 0

    def always_insufficient(_state):
        return {
            "verified_claims": [],
            "unsupported_claims": [{"claim": "Needs deeper proof"}],
            "contradictions": [],
            "current_route": "needs_more_research",
        }

    def counting_critic(state):
        nonlocal critic_calls
        critic_calls += 1
        next_iter = int(state.get("research_iteration", 0)) + 1
        return {
            "research_iteration": next_iter,
            "critic_feedback": {"iteration": next_iter},
        }

    app = build_workflow(
        handlers=_mock_handlers(
            verification=always_insufficient,
            critic=counting_critic,
        )
    )
    final_state = app.invoke(create_initial_state("Complex query", max_iterations=2))

    assert critic_calls == 2
    assert final_state["research_iteration"] == 2
    assert final_state["completion_status"] == "degraded"


def test_workflow_isolates_specialist_failure() -> None:
    def failing_web(_state):
        raise RuntimeError("Simulated DuckDuckGo timeout")

    app = build_workflow(handlers=_mock_handlers(web=failing_web))
    final_state = app.invoke(create_initial_state("Resilience test"))

    assert final_state["completion_status"] == "degraded"
    assert len(final_state["errors"]) == 1
    assert final_state["errors"][0]["agent"] == "web"
    assert final_state["errors"][0]["error_type"] == "RuntimeError"
    assert "Failed agents include web" in final_state["final_answer"]
    assert "Simulated DuckDuckGo timeout" not in str(final_state)
    assert len(final_state["academic_evidence"]) == 1


def test_critic_failure_still_consumes_iteration_budget():
    def fail(_):
        raise RuntimeError("internal")

    app = build_workflow(
        handlers=_mock_handlers(
            verification=lambda _: {"current_route": "needs_more_research"},
            critic=fail,
        )
    )
    result = app.invoke(create_initial_state("Complex question", max_iterations=2))
    assert result["research_iteration"] == 2
    assert len(result["web_evidence"]) == 3
    assert result["completion_status"] == "failed"
    assert "critic" in result["final_answer"]


def test_missing_specialist_never_invents_sources(monkeypatch):
    from src.agents import specialists

    monkeypatch.setattr(specialists, "search_web", None)
    app = build_workflow(handlers=dict(academic=lambda _: {}))
    result = app.invoke(create_initial_state("Query about whales", max_iterations=1))
    assert not result["sources"] and not result["web_evidence"]
    assert not result["verified_claims"]
    assert result["completion_status"] == "failed"
    assert "web" in result["final_answer"]


@pytest.mark.parametrize("agent", ["verification", "report"])
def test_critical_agent_failure_is_visible_and_cannot_publish_findings(agent):
    def fail(_state):
        raise RuntimeError("private request details")

    result = build_workflow(handlers=_mock_handlers(**{agent: fail})).invoke(
        create_initial_state("Query about whales")
    )
    assert result["completion_status"] == "failed"
    assert agent in result["final_answer"]
    assert "private request details" not in str(result)
    if agent == "verification":
        assert result["verified_claims"] == []
        assert "No verified findings" in result["final_answer"]


def test_files_only_uses_the_available_slot_for_data(monkeypatch):
    from src.agents.planning import supervise

    monkeypatch.setenv("MAX_PARALLEL_TASKS", "1")
    state = create_initial_state("Average latency", allowed_agents=["knowledge", "data_analysis"])
    state["research_plan"] = [
        {"agent": "web"},
        {"agent": "knowledge", "dependencies": ["unavailable"]},
        {"agent": "data_analysis"},
    ]
    assert supervise(state)["selected_agents"] == ["data_analysis"]


def test_workflow_can_start_with_empty_data_folder(tmp_path, monkeypatch):
    from src.memory import get_sqlite_checkpointer, make_thread_config

    db = tmp_path / "data" / "checkpoints.sqlite"
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(db))
    saver = get_sqlite_checkpointer()
    try:
        app = build_workflow(checkpointer=saver)
        state = create_initial_state(
            "Analyze my dataset", allowed_agents=["data_analysis"], max_iterations=1
        )
        result = app.invoke(state, make_thread_config("fresh"))
        assert db.is_file()
        assert result["sources"] == []
        assert "No verified findings" in result["final_answer"]
    finally:
        saver.conn.close()
