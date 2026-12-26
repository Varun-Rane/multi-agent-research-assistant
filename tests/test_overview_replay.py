"""Offline replay of public passages from the failed December 25 overview."""

import json
from pathlib import Path

import pytest

from src.agents import articles, report, specialists, verification
from src.agents.critic import focused_query
from src.agents.scope import research_scope
from src.state import create_initial_state
from src.tools.web_search import WebSearchResult
from src.workflow import build_workflow

FIXTURE = (
    Path(__file__).resolve().parents[1] / "research_quality_pack/fixtures/overview_passages.json"
)


@pytest.mark.parametrize("mode", ["empty", "reject", "select"])
def test_replay_overview(mode, monkeypatch):
    rows = json.loads(FIXTURE.read_text(encoding="utf8"))
    originals = {row["source_id"]: row["content"] for row in rows}
    calls = []

    def assess(agent, template, inputs, **kwargs):
        assert agent == "verification"
        assert inputs["intent"] == "overview" and "history" in inputs["objectives"]
        assert "Candidate claims" in template
        evidence = json.loads(inputs["evidence"])
        assert {item["source_id"]: item["passage"] for item in evidence} == originals
        calls.append(len(evidence))
        decisions = []
        if mode != "empty":
            decisions = [
                dict(
                    passage_number=row["number"],
                    status="verified"
                    if mode == "select" and "air arm" in row["passage"]
                    else "unsupported",
                    rationale="Relevant definition"
                    if "air arm" in row["passage"]
                    else "Outside scope",
                )
                for row in evidence
            ]
        result = verification.VerificationSchema.model_validate(
            dict(
                claims=decisions,
                evidence_sufficient=False,
                sufficiency_reason="No specific claims were provided for verification."
                if mode == "empty"
                else "Missing roles",
            )
        )
        return result, {"agent": "verification", "status": "completed"}

    monkeypatch.setattr(verification, "invoke_agent_llm", assess)
    monkeypatch.setattr(
        specialists, "search_duckduckgo", lambda *a, **k: [WebSearchResult(**r) for r in rows]
    )
    monkeypatch.setattr(
        report, "invoke_agent_llm", lambda *a, **k: pytest.fail("unexpected synthesis")
    )
    state = build_workflow().invoke(create_initial_state("Indian Air Force", max_iterations=1))
    assert calls == [3]
    event = next(e for e in state["agent_execution_results"] if e["agent"] == "verification")
    assert event["eligible"] == event["relevant"] == event["generated"] == 3
    assert event["sources_read"] == event["sources_found"] == 3
    if mode == "reject":
        assert not state["verified_claims"] and len(state["unsupported_claims"]) == 3
        assert "air arm" not in state["final_answer"]
        return
    assert "air arm" in state["answer"] and "air arm" in state["final_answer"]
    assert "No specific claims" not in state["final_answer"]
    for fact in state["verified_claims"]:
        (sid,) = fact["source_ids"]
        assert fact["claim"] == originals[sid] and f"[{sid}]" in state["final_answer"]
    if mode == "empty":
        assert event["model_decisions"] == 0 and event["extractive_only"]
        assert "exact source matching" in state["final_answer"]
        assert state["completion_status"] == "degraded"
    else:
        assert len(state["verified_claims"]) == 1 and len(state["unsupported_claims"]) == 2


def test_target_one_uncovered_organization_objective():
    brief = research_scope("Example University", ["web"])
    state = {
        "structured_query": brief,
        "user_query": "Example University",
        "verified_claims": [{"claim": "Example University is a university founded in 1980."}],
    }
    first = focused_query(state, "web", "untrusted private detail")
    assert first == "Example University organizational structure"
    state["research_plan"] = [{"description": first}]
    assert (
        focused_query(state, "web", "untrusted private detail")
        == "Example University roles and responsibilities"
    )


def test_paraphrase_survives_while_reversed_meaning_and_false_number_are_removed(monkeypatch):
    facts = {1: {"claim": "The institution was founded in 1950.", "source_ids": ["s"]}}
    draft = articles.Article(
        paragraphs=[
            articles.Paragraph(text=t, findings=[1])
            for t in (
                "The institution began in 1950.",
                "The institution was not founded in 1950.",
                "The institution was founded in 1951.",
            )
        ]
    )

    def review(agent, template, inputs, **kwargs):
        rows = json.loads(inputs["checks"])
        assert [x["number"] for x in rows] == [1]
        return articles.SourceReview(supported_paragraphs=[1]), {"status": "completed"}

    monkeypatch.setattr(articles, "invoke_agent_llm", review)
    kept, _ = articles.checked_paragraphs(draft, facts, None, allow_paraphrase=True)
    assert kept == [("", "The institution began in 1950.", ["s"])]
