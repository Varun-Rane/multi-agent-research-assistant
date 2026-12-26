"""Regression coverage for provenance checks and degraded report generation."""

import pytest
from langchain_core.runnables import RunnableLambda

from src.agents.report import write_report
from src.agents.verification import verify
from src.state import create_initial_state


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
    result = verify(state)
    assert [c["claim"] for c in result["verified_claims"]] == [
        "Solar energy production was 10 MWh."
    ]
    assert result["current_route"] == "needs_more_research"
    assert "piano" in result["unsupported_claims"][0]["claim"]
    del state["web_evidence"][0]["content"]
    assert not verify(state)["verified_claims"]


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
    result = verify(_state(), llm=_Assessment(claim, ids))
    assert result["verified_claims"] == []
    assert result["unsupported_claims"][0]["status"] == "unsupported"
    assert result["unsupported_claims"][0]["source_ids"] == []
    assert result["current_route"] == "needs_more_research"


def test_supported_claim_only_retains_citations_that_support_it():
    claim = "Solar energy production was 10 MWh."
    result = verify(_state(), llm=_Assessment(claim, ["one", "two", "fake"]))
    assert result["verified_claims"][0]["source_ids"] == ["one"]
    assert result["current_route"] == "sufficient"


@pytest.mark.parametrize(
    ("selection", "accepted"),
    [
        ({"passage_number": 1}, True),
        ({"passage_number": 0}, False),
        ({"passage_number": 2}, False),
        ({"passage_number": 1, "source_ids": ["two"]}, False),
        ({"passage_number": 1, "claim": "Solar energy production was 99 MWh."}, False),
        ({"passage_number": 1, "status": "partially_supported"}, False),
    ],
)
def test_numbered_verification_uses_only_the_selected_original(selection, accepted):
    model = _Assessment("", [])
    model.claim = {"status": "verified", **selection}
    claims = verify(_state(), llm=model)["verified_claims"]
    if accepted:
        assert [(c["claim"], c["source_ids"]) for c in claims] == [
            ("Solar energy production was 10 MWh.", ["one"])
        ]
    else:
        assert not claims


def test_model_selects_passage_numbers_and_cannot_duplicate_a_finding():
    from src.agents.verification import ClaimAssessment, VerificationSchema

    fields = ClaimAssessment.model_json_schema()["properties"]
    assert "passage_number" in fields
    assert "claim" not in fields and "source_ids" not in fields
    assessment = VerificationSchema(
        claims=[
            ClaimAssessment(passage_number=1, status="verified", rationale=reason)
            for reason in ["Direct evidence", "Another reason"]
        ]
    )
    model = _Assessment("", [])
    model.with_structured_output = lambda schema: RunnableLambda(lambda _: assessment)
    assert len(verify(_state(), llm=model)["verified_claims"]) == 1


@pytest.mark.parametrize("approved", [True, False])
def test_comparison_report_checks_each_section_or_groups_original_quotes(monkeypatch, approved):
    from src.agents import articles, report

    state = _verified_state()
    state["user_query"] = "Compare solar and wind."
    state["structured_query"] = {"intent": "comparison", "entities": ["solar", "wind"]}
    state["verified_claims"].append({"claim": "Wind output was 5 MWh.", "source_ids": ["two"]})

    def respond(agent, *args, **kwargs):
        event = {"agent": agent, "status": "completed"}
        if agent == "article_review":
            return articles.SourceReview(supported_paragraphs=[1, 2] if approved else [1]), event
        return articles.Article(
            paragraphs=[
                articles.Paragraph(heading="Solar", text="Solar produced 10 MWh.", findings=[1]),
                articles.Paragraph(heading="Wind", text="Wind produced 5 MWh.", findings=[2]),
            ]
        ), event

    monkeypatch.setattr(report, "invoke_agent_llm", respond)
    monkeypatch.setattr(articles, "invoke_agent_llm", respond)
    output = write_report(state)["final_answer"]
    if approved:
        assert "Solar produced 10 MWh. [one]" in output
        assert "Wind produced 5 MWh. [two]" in output
    else:
        assert "Wind produced" not in output
        assert "Source excerpts · wind" in output and "Source excerpts · solar" in output
        assert "Wind output was 5 MWh.” [two]" in output


def test_shared_generic_term_does_not_verify_a_different_subject():
    state = create_initial_state("What is the capital of France?")
    state["sources"] = [{"source_id": "one"}]
    state["web_evidence"] = [{"source_id": "one", "content": "The capital of Italy is Rome."}]
    assert not verify(state)["verified_claims"]


@pytest.mark.parametrize(
    "text",
    [
        '"What is the mean latency?",',
        "**What is the mean latency?**",
        "`result = df.latency.mean()`.",
    ],
)
def test_questions_and_standalone_inline_code_are_not_findings(text):
    state = create_initial_state("What is the mean latency?")
    state["sources"] = [{"source_id": "doc"}]
    state["rag_evidence"] = [{"source_id": "doc", "excerpt": text}]
    assert not verify(state)["verified_claims"]


def test_overlapping_chunks_on_one_page_give_one_finding():
    state = create_initial_state("What is the mean latency?")
    statement = "The mean latency is 20 ms."
    state["sources"] = [
        {"source_id": sid, "file_path": "study.pdf", "page": 2} for sid in ("one", "two")
    ]
    state["rag_evidence"] = [
        {"source_id": "one", "excerpt": "Benchmark results. " + statement},
        {"source_id": "two", "excerpt": statement + " Further discussion."},
    ]
    claims = verify(state)["verified_claims"]
    assert [c["claim"] for c in claims] == [statement]
    assert claims[0]["source_ids"] == ["one"]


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
    result = verify(state, llm=model)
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
    result = verify(state)
    assert result["current_route"] == "sufficient"
    assert "7" in result["verified_claims"][0]["claim"]
    assert "500" not in str(result["verified_claims"])


def _verified_state():
    state = _state()
    state["web_evidence"].pop()
    state.update(verify(state, llm=_Assessment("Solar energy production was 10 MWh.", ["one"])))
    return state


def test_successful_report_and_visible_upstream_failure():
    state = _verified_state()
    llm = RunnableLambda(lambda _: "Solar energy production was 10 MWh. [one]")
    good = write_report(state, llm=llm)
    assert good["completion_status"] == "completed"
    assert "Degraded" not in good["final_answer"]
    state["errors"] = [{"agent": "academic", "message": "private details"}]
    partial = write_report(state, llm=llm)
    assert partial["completion_status"] == "degraded"
    assert "academic" in partial["final_answer"]
    assert "private details" not in partial["final_answer"]
    assert "10 MWh" in partial["final_answer"]


@pytest.mark.parametrize(
    "response",
    [
        "",
        None,
        "An unsupported report [bogus]",
        "No citations",
        "Solar energy production was 999 MWh. [one]",
    ],
)
def test_invalid_report_falls_back_explicitly(response, tmp_path):
    result = write_report(
        _verified_state(),
        llm=RunnableLambda(lambda _: response),
        export_formats=["md"],
        export_dir=tmp_path,
    )
    assert result["completion_status"] == "degraded"
    assert "deterministic report template" in result["final_answer"]
    assert "10 MWh" in result["final_answer"]
    assert "[bogus]" not in result["final_answer"]
    assert "999" not in result["final_answer"]
    assert next(tmp_path.glob("*.md")).read_text("utf-8") == result["final_answer"]


def test_model_errors_do_not_leak_into_state_or_reports():
    def fail(_):
        raise RuntimeError("private request details")

    result = write_report(_verified_state(), llm=RunnableLambda(fail))
    assert "private request details" not in str(result)
    assert result["agent_execution_results"][0]["error_type"] == "RuntimeError"
    assert "LLM unavailable" in result["final_answer"]


def test_no_evidence_suppresses_generative_synthesis():
    calls = []
    result = write_report(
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
    state.update(verify(state))
    report = write_report(state)["final_answer"]
    assert len(state["unsupported_claims"]) == 1
    assert "Unrelated example passage" not in report
    assert report.count("### bench.csv") == 1
    assert report.index("mean of latency") < report.index("Degraded execution")


def test_metric_matching_ignores_filename_and_column_list():
    state = create_initial_state("Compare mean accuracy and latency in my benchmark dataset.")
    state["sources"] = [{"source_id": "data", "type": "dataset"}]
    state["data_analysis_results"] = [
        {
            "source_id": "data",
            "agent": "data_analysis",
            "file_name": "accuracy.csv",
            "row_count": 2,
            "column_count": 3,
            "columns": ["accuracy", "latency", "size"],
            "numeric_summary": {
                "accuracy": {"mean": 0.85},
                "latency": {"mean": 30},
                "size": {"mean": 50},
            },
        }
    ]
    findings = verify(state)["verified_claims"]
    assert [item["claim"] for item in findings] == [
        "The mean of accuracy in accuracy.csv is 0.85.",
        "The mean of latency in accuracy.csv is 30.",
    ]


def test_benchmark_report_requires_both_source_types():
    state = create_initial_state("Compare my uploaded benchmark results with published papers.")
    state["sources"] = [
        {"source_id": "csv", "type": "dataset"},
        {"source_id": "paper", "type": "academic"},
    ]
    state["verified_claims"] = [
        {"claim": "Dataset metric.", "source_ids": ["csv"]},
        {"claim": "Study metric.", "source_ids": ["paper"]},
    ]
    partial = write_report(state, llm=RunnableLambda(lambda _: "Only the dataset [csv]"))
    assert partial["completion_status"] == "degraded"
    assert "Only the dataset" not in partial["final_answer"]
    complete = write_report(state, llm=RunnableLambda(lambda _: "Dataset [csv] and study [paper]"))
    assert complete["completion_status"] == "completed"


def test_report_cannot_swap_numbers_across_valid_citations():
    state = _verified_state()
    state["verified_claims"].append({"claim": "Wind output was 5 MWh.", "source_ids": ["two"]})
    swapped = "Solar production was 5 MWh. [one]\nWind output was 10 MWh. [two]"
    result = write_report(state, llm=RunnableLambda(lambda _: swapped))
    assert "A reported number" in result["final_answer"]
    assert swapped not in result["final_answer"]
    assert "Solar energy production was 10 MWh. [one]" in result["final_answer"]


def test_model_report_cannot_call_two_pages_of_one_file_a_comparison():
    state = create_initial_state("Compare these two documents")
    state["sources"] = [
        {"source_id": "a", "type": "document", "file_path": "left.pdf", "page": 1},
        {"source_id": "b", "type": "document", "file_path": "left.pdf", "page": 2},
        {"source_id": "c", "type": "document", "file_path": "right.txt", "page": 1},
    ]
    state["verified_claims"] = [
        {"claim": "Left finding.", "source_ids": ["a", "b"]},
        {"claim": "Right finding.", "source_ids": ["c"]},
    ]
    result = write_report(state, llm=RunnableLambda(lambda _: "Only left [a] and [b]"))
    assert "Only left" not in result["final_answer"]
    assert "Right finding. [c]" in result["final_answer"]
    assert result["completion_status"] == "degraded"


@pytest.mark.parametrize(
    "draft",
    [
        "Solar energy production was 10 MWh.\nWind output was 5 MWh. [two]\nReferences [one]",
        "Solar energy production was 10 mWh. [one]",
        "Solar energy production was not 10 MWh. [one]",
        "Wind output was 10 MWh. [one]",
        "Wind output was 10 MWh. [two] Solar energy production was 5 MWh. [one]",
        "Solar energy production was 10 MWh. [one] [two]",
        "Solar energy production was 10 MWh. [one]\nThis proves the policy always works.",
    ],
)
def test_each_report_statement_must_match_its_own_evidence(draft):
    state = _verified_state()
    state["verified_claims"].append({"claim": "Wind output was 5 MWh.", "source_ids": ["two"]})
    report = write_report(state, llm=RunnableLambda(lambda _: draft))
    assert report["completion_status"] == "degraded"
    assert "deterministic report template" in report["final_answer"]
    assert "Solar energy production was 10 MWh. [one]" in report["final_answer"]
    assert "Wind output was 5 MWh. [two]" in report["final_answer"]
    assert draft not in report["final_answer"]


def test_conflicts_are_derived_from_verified_passages_even_when_a_model_disagrees(monkeypatch):
    from src.agents import verification

    state = _state()
    statements = ["Solar energy production was 10 MWh.", "Solar energy production was 20 MWh."]
    state["web_evidence"][1]["content"] = statements[1]
    assessment = verification.VerificationSchema.model_validate(
        {
            "claims": [
                {"claim": text, "source_ids": [sid], "status": "verified"}
                for sid, text in zip(["one", "two"], statements, strict=True)
            ],
            "contradictions": [
                {
                    "topic": "Invented topic",
                    "description": "The sources differ by 999 MWh.",
                    "conflicting_source_ids": ["one", "two"],
                }
            ],
        }
    )
    monkeypatch.setattr(
        verification,
        "assess_passages",
        lambda *args: (assessment, {"agent": "verification", "status": "completed"}),
    )
    result = verify(state)
    (conflict,) = result["contradictions"]
    assert "10 MWh" in conflict["description"] and "20 MWh" in conflict["description"]
    assert "999" not in str(result)
    assessment.claims.pop()
    rejected = verify(state)
    assert not rejected["contradictions"]
    assert rejected["current_route"] == "needs_more_research"


def test_matching_statements_with_opposite_polarity_need_review():
    state = create_initial_state("Is the turbine operational?")
    state["sources"] = [{"source_id": "a"}, {"source_id": "b"}]
    state["web_evidence"] = [
        {"source_id": "a", "content": "The turbine is operational."},
        {"source_id": "b", "content": "The turbine is not operational."},
    ]
    result = verify(state)
    assert result["current_route"] == "needs_more_research"
    (conflict,) = result["contradictions"]
    assert conflict["topic"] == "Opposite statements"
    assert conflict["conflicting_source_ids"] == ["a", "b"]
    state["web_evidence"][1]["content"] = "The turbine is operational in summer."
    assert not verify(state)["contradictions"]


def test_a_missing_unit_cannot_hide_conflicting_sources():
    state = create_initial_state("What is the mean latency?")
    state["sources"] = [{"source_id": sid} for sid in ("a", "b", "c")]
    state["web_evidence"] = [
        {"source_id": "a", "content": "Mean latency was 20."},
        {"source_id": "b", "content": "Mean latency was 20 ms."},
        {"source_id": "c", "content": "Mean latency was 0.03 s."},
    ]
    result = verify(state)
    assert "missing unit" in result["verification_gap"]
    (conflict,) = result["contradictions"]
    assert set(conflict["conflicting_source_ids"]) == {"b", "c"}


def test_selected_findings_lead_both_answer_and_report_without_dropping_other_evidence():
    state = _verified_state()
    state["verified_claims"].append({"claim": "Wind output was 5 MWh.", "source_ids": ["two"]})
    result = write_report(state, llm=RunnableLambda(lambda _: "Wind output was 5 MWh. [two]"))
    assert result["completion_status"] == "completed"
    assert result["verified_claims"][0]["source_ids"] == ["two"]
    report = result["final_answer"]
    assert report.index("Wind output") < report.index("Solar energy production")
    assert report.count("Wind output") == 1 and "## References" in report


@pytest.mark.parametrize(
    "problem",
    [
        "",
        "wrong_number",
        "wrong_unit",
        "wrong_sign",
        "negation",
        "unknown_id",
        "rejected",
        "review_failure",
    ],
)
def test_blog_draft_and_paragraph_review_use_only_cited_evidence(monkeypatch, problem):
    from src.agents import articles

    state = _verified_state()
    state["structured_query"]["article_topic"] = "Local energy"
    state["verified_claims"].append({"claim": "Wind output was 5 MWh.", "source_ids": ["two"]})

    def respond(agent, template, inputs, **kwargs):
        event = {"agent": agent, "status": "completed"}
        if agent == "article_review":
            if problem == "review_failure":
                return None, {"agent": agent, "status": "failed"}
            supported = [1] if problem == "rejected" else [1, 2]
            return articles.SourceReview(supported_paragraphs=supported), event
        draft = articles.Article(
            paragraphs=[
                articles.Paragraph(text="Solar panels produced 10 MWh.", findings=[1]),
                articles.Paragraph(
                    heading="Wind energy",
                    text={
                        "wrong_number": "Wind generated 10 MWh.",
                        "wrong_unit": "Wind generated 5 mWh.",
                        "wrong_sign": "Wind generated −5 MWh.",
                        "negation": "Wind generated no power.",
                    }.get(problem, "Wind generated 5 MWh."),
                    findings=[99] if problem == "unknown_id" else [2],
                ),
            ]
        )
        return draft, event

    monkeypatch.setattr(articles, "invoke_agent_llm", respond)
    result = write_report(state)
    article = result["final_answer"]
    assert result["agent_execution_results"][-1]["agent"] == "report"
    if problem:
        assert result["completion_status"] == "degraded"
        assert "Source excerpts" in article and "Wind generated" not in article
    else:
        assert result["completion_status"] == "completed"
        assert "## Wind energy" in article and "Solar panels produced 10 MWh. [one]" in article
        assert "Wind generated 5 MWh. [two]" in article
    assert "## References" in article and "[one]" in article and "[two]" in article


def test_article_keeps_reviewed_sections_when_one_paragraph_is_wrong(monkeypatch):
    from src.agents import articles

    state = _verified_state()
    state["structured_query"]["article_topic"] = "Local energy"
    state["verified_claims"].append({"claim": "Wind output was 5 MWh.", "source_ids": ["two"]})

    def respond(agent, template, inputs, **kwargs):
        event = {"agent": agent, "status": "completed"}
        if agent == "article_review":
            assert "999" not in inputs["checks"]
            return articles.SourceReview(supported_paragraphs=[1, 4]), event
        return articles.Article(
            paragraphs=[
                articles.Paragraph(text="Solar panels produced 10 MWh.", findings=[1]),
                articles.Paragraph(text="Wind generated 999 MWh.", findings=[2]),
                articles.Paragraph(text="Solar output doubled.", findings=[1]),
                articles.Paragraph(heading="Wind", text="Wind generated 5 MWh.", findings=[2]),
            ]
        ), event

    monkeypatch.setattr(articles, "invoke_agent_llm", respond)
    result = write_report(state)
    assert result["completion_status"] == "degraded"
    article = result["final_answer"]
    assert "Solar panels produced 10 MWh. [one]" in article
    assert "Wind generated 5 MWh. [two]" in article
    assert "999" not in article and "doubled" not in article and "were omitted" in article


@pytest.mark.parametrize("omit_update", [False, True])
def test_reviewed_timeline_must_retain_the_current_period(monkeypatch, omit_update):
    from datetime import date

    from src.agents import articles

    year = date.today().year
    state = _verified_state()
    state["structured_query"].update(article_topic="Silver Lake Railway", brief=True, timeline=True)
    state["verified_claims"] = [
        {"claim": "Silver Lake Railway opened its first station in 1901.", "source_ids": ["one"]},
        {"claim": "Silver Lake Railway added a branch in 1920.", "source_ids": ["two"]},
        {"claim": f"Silver Lake Railway reopened the station in {year}.", "source_ids": ["two"]},
    ]

    def respond(agent, template, inputs, **kwargs):
        event = {"agent": agent, "status": "completed"}
        if agent == "article_review":
            assert "currently operates" not in inputs["checks"]
            accepted = [1, 2] if omit_update else [1, 2, 3]
            return articles.SourceReview(supported_paragraphs=accepted), event
        return articles.Article(
            paragraphs=[
                articles.Paragraph(text="A first station opened in 1901.", findings=[1]),
                articles.Paragraph(text="The railway added a branch in 1920.", findings=[2]),
                articles.Paragraph(text=f"The station reopened in {year}.", findings=[3]),
                articles.Paragraph(text="The railway currently operates nationwide.", findings=[1]),
            ]
        ), event

    monkeypatch.setattr(articles, "invoke_agent_llm", respond)
    report = write_report(state)["final_answer"]
    assert str(year) in report and "1901" in report and "currently operates" not in report
    assert ("Source excerpts" in report) == omit_update
    assert "A first station opened in 1901. [one]" in report
    if omit_update:
        assert f"“Silver Lake Railway reopened the station in {year}.” [two]" in report
        assert f"The station reopened in {year}." not in report


def test_brief_spreads_milestones_across_the_timeline():
    from src.agents.articles import timeline_findings

    years = [1901, 1903, 1904, 1905, 1918, 1965, 1991]
    claims = [{"claim": f"The railway added a station in {y}."} for y in years]
    assert timeline_findings(claims, 4) == [claims[i] for i in (0, 4, 5, 6)]
