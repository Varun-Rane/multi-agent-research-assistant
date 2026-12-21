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
    assert route_after_query_understanding(state) == "research_planner"
    state["requires_human_approval"] = True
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


def test_workflow_bounded_critic_loop_terminates():
    def fresh_evidence(state):
        iteration = state["research_iteration"]
        return {
            "web_evidence": [{"source_id": f"source_{iteration}", "content": f"Round {iteration}"}]
        }

    app = build_workflow(
        handlers=_mock_handlers(
            web=fresh_evidence,
            academic=fresh_evidence,
            verification=lambda _: {"current_route": "needs_more_research"},
        )
    )
    result = app.invoke(create_initial_state("Complex query", max_iterations=2))
    events = result["agent_execution_results"]
    assert sum(e["agent"] == "critic" for e in events) == 2
    assert result["research_iteration"] == 2
    assert len(result["web_evidence"]) == 3
    assert result["completion_status"] == "degraded"
    assert "limit" in result["stop_reason"]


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


def test_critic_failure_stops_without_replaying_the_plan():
    def fail(_):
        raise RuntimeError("internal")

    app = build_workflow(
        handlers=_mock_handlers(
            verification=lambda _: {"current_route": "needs_more_research"},
            critic=fail,
        )
    )
    result = app.invoke(create_initial_state("Complex question", max_iterations=2))
    assert result["research_iteration"] == 1
    assert len(result["web_evidence"]) == 1
    assert "critic failed" in result["stop_reason"]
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


def test_one_slot_finishes_every_ready_task_and_uses_its_own_query(monkeypatch):
    from src.agents.specialists import task_query

    monkeypatch.setenv("MAX_PARALLEL_TASKS", "1")
    tasks = [
        {
            "task_id": "compare",
            "agent": "web",
            "description": "Compare methods",
            "dependencies": ["find"],
        },
        {"task_id": "find", "agent": "academic", "description": "Find studies"},
        {"task_id": "check", "agent": "web", "description": "Check benchmarks"},
    ]
    calls = []

    def collect(agent):
        def run(state):
            assert sum(t["status"] == "running" for t in state["research_plan"]) == 1
            calls.append(task_query(state, agent))
            return {"agent_execution_results": [{"agent": agent, "status": "completed"}]}

        return run

    app = build_workflow(
        handlers={
            "research_planner": lambda _: {
                "research_plan": [dict(t, status="pending") for t in tasks]
            },
            "web": collect("web"),
            "academic": collect("academic"),
            "verification": lambda _: {"current_route": "sufficient"},
        }
    )
    result = app.invoke(create_initial_state("Compare published benchmarks"))
    assert calls == ["Find studies", "Compare methods", "Check benchmarks"]
    assert [t["status"] for t in result["research_plan"]] == ["completed"] * 3
    assert [e["task_id"] for e in result["agent_execution_results"] if "task_id" in e] == [
        "find",
        "compare",
        "check",
    ]


def test_failed_or_circular_dependencies_do_not_run_or_loop():
    calls = []

    def fail(_):
        calls.append("academic")
        raise TimeoutError("unavailable")

    plan = [
        {"task_id": "first", "agent": "academic", "status": "pending"},
        {"task_id": "blocked", "agent": "web", "status": "pending", "dependencies": ["first"]},
        {"task_id": "cycle", "agent": "web", "status": "pending", "dependencies": ["cycle"]},
    ]
    app = build_workflow(
        handlers={
            "research_planner": lambda _: {"research_plan": plan},
            "academic": fail,
            "web": lambda _: calls.append("web"),
            "verification": lambda _: {"current_route": "report"},
        }
    )
    result = app.invoke(create_initial_state("Find published benchmarks"))
    assert calls == ["academic"]
    assert [task["status"] for task in result["research_plan"]] == ["failed"] * 3
    assert "dependency" in result["research_plan"][1]["reason"]
    assert result["completion_status"] == "failed"


def test_serial_task_runs_alone_and_duplicate_plans_are_rejected():
    from src.agents.planning import ResearchPlanSchema, supervise

    task = {"task_id": "a", "agent": "academic", "description": "Study", "can_run_parallel": False}
    plan = [task, {"task_id": "b", "agent": "web", "description": "Search"}]
    assert supervise({"research_plan": plan})["selected_agents"] == ["academic"]
    with pytest.raises(ValueError, match="distinct"):
        ResearchPlanSchema.model_validate({"subtasks": [task, dict(task, task_id="copy")]})


def test_benchmark_comparison_keeps_both_sources_across_batches(tmp_path, monkeypatch):
    from src.agents import specialists

    monkeypatch.setenv("MAX_PARALLEL_TASKS", "1")
    csv = tmp_path / "bench.csv"
    csv.write_text("accuracy,latency\n0.8,20\n0.9,40\n", encoding="utf-8")
    state = create_initial_state(
        "Compare mean accuracy in my benchmark dataset with published papers.",
        uploaded_documents=[{"file_path": str(csv), "file_type": "csv"}],
        allowed_agents=["data_analysis", "academic"],
        max_iterations=1,
    )
    calls = []

    def papers(current):
        assert current["data_analysis_results"][0]["numeric_summary"]["accuracy"]["mean"] == 0.85
        calls.append("academic")
        return {"agent_execution_results": [{"agent": "academic", "status": "completed"}]}

    graph = build_workflow(handlers={"academic": papers})
    result = graph.invoke(state)
    assert calls == ["academic", "academic"]
    events = [e["agent"] for e in result["agent_execution_results"]]
    assert events.count("data_analysis") == events.count("research_planner") == 1
    assert events.count("verification") == 1
    assert result["stop_reason"] == "The follow-up found no new evidence."
    assert "No matching paper" in result["final_answer"]
    assert result["research_plan"][-1]["description"] == "accuracy benchmark results"
    assert len(result["data_analysis_results"]) == 1
    assert {t["agent"] for t in result["research_plan"]} == {"academic", "data_analysis"}
    assert result["verified_claims"][0]["source_ids"] == ["data_1_bench"]
    assert "0.85" in result["verified_claims"][0]["claim"]
    assert not result["academic_evidence"]
    assert "data_analysis_results" not in specialists.analyze_data(result)


def test_repeated_hit_stops_before_another_verification():
    calls = []

    def retrieve(state):
        from src.agents.specialists import task_query

        calls.append(task_query(state, "web"))
        return {
            "web_evidence": [
                {"source_id": "same", "content": "Irrelevant passage.", "rank": len(calls)}
            ],
            "sources": [{"source_id": "same", "type": "web"}],
        }

    graph = build_workflow(handlers={"web": retrieve})
    result = graph.invoke(
        create_initial_state("Research wind turbines", allowed_agents=["web"], max_iterations=5)
    )
    assert len(set(calls)) == len(calls) == 2
    assert len(result["web_evidence"]) == len(result["sources"]) == 1
    assert "no new evidence" in result["stop_reason"]
    assert not result["verified_claims"]


def test_critic_can_decline_or_request_a_permitted_search(monkeypatch):
    from src.agents import critic

    state = create_initial_state("Compare wind energy measurements", allowed_agents=["web"])
    state["research_plan"] = [
        {"task_id": "x", "agent": "web", "description": "First", "status": "completed"}
    ]
    decision = critic.CriticReviewSchema(requires_additional_research=False)
    monkeypatch.setattr(
        critic,
        "invoke_agent_llm",
        lambda *args, **kw: (decision, {"agent": "critic", "status": "completed"}),
    )
    stopped = critic.review(state)
    assert stopped["research_plan"] == state["research_plan"] and stopped["stop_reason"]
    decision.requires_additional_research = True
    decision.target_agent = "academic"
    decision.recommended_followups = ["private dataset value 999, investigate wind measurements"]
    update = critic.review(state)
    task = update["research_plan"][-1]
    assert (
        task["agent"] == "web"
        and "private" not in task["description"]
        and "999" not in task["description"]
    )
    state.update(update)
    state["research_plan"][-1]["status"] = "completed"
    state["research_plan"][-1]["description"] = task["description"].upper() + "?  "
    assert "already run" in critic.review(state)["stop_reason"]


def test_files_only_no_sources_skips_refinement_and_external_search():
    def unexpected(_):
        pytest.fail("No paid or external work should run for an empty local request")

    graph = build_workflow(
        handlers={"web": unexpected, "academic": unexpected, "critic": unexpected}
    )
    result = graph.invoke(
        create_initial_state(
            "Check the uploaded data", allowed_agents=["data_analysis", "knowledge"]
        )
    )
    assert not result["research_plan"]
    assert result["research_iteration"] == 0
    assert "Add a document" in result["stop_reason"]


def test_followup_adds_new_evidence_keeps_original_and_stops_when_supported():
    def paper(state):
        if state["research_iteration"] == 0:
            return {}
        return {
            "academic_evidence": [
                {"source_id": "p", "abstract": "Benchmark mean accuracy is 0.9."}
            ],
            "sources": [{"source_id": "p", "type": "academic"}],
        }

    def profile(_):
        return {
            "data_analysis_results": [
                {
                    "source_id": "d",
                    "agent": "data_analysis",
                    "row_count": 2,
                    "column_count": 1,
                    "numeric_summary": {"accuracy": {"mean": 0.9}},
                }
            ],
            "sources": [{"source_id": "d", "type": "dataset"}],
        }

    graph = build_workflow(handlers={"academic": paper, "data_analysis": profile})
    state = create_initial_state(
        "Compare my uploaded benchmark mean accuracy with published results",
        uploaded_documents=[{"file_name": "local.csv"}],
        allowed_agents=["academic", "data_analysis"],
    )
    result = graph.invoke(state)
    assert [t["agent"] for t in result["research_plan"]] == [
        "data_analysis",
        "academic",
        "academic",
    ]
    assert result["current_route"] == "sufficient" and not result["comparison_gap"]
    assert result["research_iteration"] == 1
    assert "[p]" in result["final_answer"] and "[d]" in result["final_answer"]
