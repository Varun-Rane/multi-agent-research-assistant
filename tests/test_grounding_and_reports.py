"""Regression coverage for provenance checks and degraded report generation."""

import pytest
from langchain_core.runnables import RunnableLambda

from src.agents import report_agent, verification_agent
from src.graph.state import create_initial_state


class _Assessment:
    def __init__(self, claim, ids, status="verified"):
        self.claim = {"claim": claim, "source_ids": ids, "status": status}

    def with_structured_output(self, schema):
        return RunnableLambda(lambda _: schema(claims=[self.claim], evidence_sufficient=True))


def _state():
    state = create_initial_state("How much solar energy was produced?")
    state["sources"] = [{"source_id": "one"}, {"source_id": "two"}]
    state["web_evidence"] = [
        {
            "source_id": "one",
            "content": "Solar energy production was 10 MWh.",
            "summary": "Solar energy production was 999 MWh.",
        },
        {"source_id": "two", "content": "The piano has 88 keys."},
    ]
    return state


def test_matching_id_and_model_summary_do_not_establish_relevance_or_support():
    state = _state()
    result = verification_agent.run(state)
    assert [c["claim"] for c in result["verified_claims"]] == [
        "Solar energy production was 10 MWh."
    ]
    assert result["current_route"] == "needs_more_research"
    assert "piano" in result["unsupported_claims"][0]["claim"]
    del state["web_evidence"][0]["content"]
    assert not verification_agent.run(state)["verified_claims"]


@pytest.mark.parametrize(
    ("claim", "ids"),
    [
        ("Solar energy production was 10 MWh.", ["two"]),
        ("Solar energy production was 10 MWh.", ["unknown"]),
        ("Solar energy production was 999 MWh.", ["one"]),
        ("Solar energy production was 10 mWh.", ["one"]),
        ("Solar energy production was not 10 MWh.", ["one"]),
        ("The piano has 88 keys.", ["two"]),
        ("An unrelated observation.", ["one", "two"]),
    ],
)
def test_model_cannot_verify_unrelated_or_invented_claims(claim, ids):
    result = verification_agent.run(_state(), llm=_Assessment(claim, ids))
    assert result["verified_claims"] == []
    assert result["unsupported_claims"][0]["status"] == "unsupported"
    assert result["unsupported_claims"][0]["source_ids"] == []
    assert result["current_route"] == "needs_more_research"


def test_supported_claim_only_retains_citations_that_support_it():
    claim = "Solar energy production was 10 MWh."
    result = verification_agent.run(_state(), llm=_Assessment(claim, ["one", "two", "fake"]))
    assert result["verified_claims"][0]["source_ids"] == ["one"]
    assert result["current_route"] == "sufficient"


def test_shared_generic_term_does_not_verify_a_different_subject():
    state = create_initial_state("What is the capital of France?")
    state["sources"] = [{"source_id": "one"}]
    state["web_evidence"] = [{"source_id": "one", "content": "The capital of Italy is Rome."}]
    assert not verification_agent.run(state)["verified_claims"]


@pytest.mark.parametrize("dated", [True, False])
def test_partial_or_outdated_evidence_cannot_satisfy_verification(dated):
    state = _state()
    if dated:
        state["web_evidence"][0]["year"] = 2000
    model = _Assessment(
        "Solar energy production was 10 MWh.",
        ["one"],
        "verified" if dated else "partially_supported",
    )
    result = verification_agent.run(state, llm=model)
    assert result["verified_claims"] == []
    assert result["unsupported_claims"][0]["status"] == "partially_supported"
    assert result["current_route"] == "needs_more_research"


def test_dataset_support_comes_from_profile_values():
    state = create_initial_state("What is the mean latency?")
    state["sources"] = [{"source_id": "bench"}]
    state["data_analysis_results"] = [
        {
            "source_id": "bench",
            "agent": "data_analysis",
            "file_name": "bench.csv",
            "row_count": 10,
            "column_count": 1,
            "columns": ["latency"],
            "numeric_summary": {"latency": {"mean": 7}},
            "summary": "The mean is 500.",
        }
    ]
    result = verification_agent.run(state)
    assert result["current_route"] == "sufficient"
    assert "7" in result["verified_claims"][0]["claim"]
    assert "500" not in str(result["verified_claims"])


def _verified_state():
    state = _state()
    state["web_evidence"].pop()
    state.update(
        verification_agent.run(
            state, llm=_Assessment("Solar energy production was 10 MWh.", ["one"])
        )
    )
    return state


def test_successful_report_and_visible_upstream_failure():
    state = _verified_state()
    llm = RunnableLambda(lambda _: "Solar energy production was 10 MWh. [one]")
    good = report_agent.run(state, llm=llm)
    assert good["completion_status"] == "completed"
    assert "Degraded" not in good["final_answer"]
    state["errors"] = [{"agent": "academic", "message": "private details"}]
    partial = report_agent.run(state, llm=llm)
    assert partial["completion_status"] == "degraded"
    assert "academic" in partial["final_answer"]
    assert "private details" not in partial["final_answer"]
    assert "10 MWh" in partial["final_answer"]


@pytest.mark.parametrize("response", ["", None, "An unsupported report [bogus]", "No citations"])
def test_invalid_report_falls_back_explicitly(response, tmp_path):
    result = report_agent.run(
        _verified_state(),
        llm=RunnableLambda(lambda _: response),
        export_formats=["md"],
        export_dir=tmp_path,
    )
    assert result["completion_status"] == "degraded"
    assert "deterministic report template" in result["final_answer"]
    assert "10 MWh" in result["final_answer"]
    assert "[bogus]" not in result["final_answer"]
    assert next(tmp_path.glob("*.md")).read_text("utf-8") == result["final_answer"]


def test_model_errors_do_not_leak_into_state_or_reports():
    def fail(_):
        raise RuntimeError("private request details")

    result = report_agent.run(_verified_state(), llm=RunnableLambda(fail))
    assert "private request details" not in str(result)
    assert result["agent_execution_results"][0]["error_type"] == "RuntimeError"
    assert "LLM unavailable" in result["final_answer"]


def test_no_evidence_suppresses_generative_synthesis():
    calls = []
    result = report_agent.run(
        create_initial_state("No results"), llm=RunnableLambda(lambda _: calls.append("called"))
    )
    assert not calls
    assert result["completion_status"] == "degraded"
    assert "No verified findings" in result["final_answer"]


def test_repeated_dataset_is_reported_once_and_rejected_text_is_not_a_finding():
    state = create_initial_state("What is the mean latency?")
    profile = {
        "source_id": "data",
        "agent": "data_analysis",
        "file_name": "bench.csv",
        "row_count": 3,
        "column_count": 1,
        "numeric_summary": {"latency": {"mean": 20}},
    }
    state["sources"] = [{"source_id": "data"}, {"source_id": "other"}]
    state["data_analysis_results"] = [profile, profile.copy()]
    state["web_evidence"] = [{"source_id": "other", "excerpt": "Unrelated example passage."}]
    state.update(verification_agent.run(state))
    report = report_agent.run(state)["final_answer"]
    assert len(state["unsupported_claims"]) == 1
    assert "Unrelated example passage" not in report
    assert report.count("### bench.csv") == 1
    assert report.index("mean of latency") < report.index("Degraded execution")
