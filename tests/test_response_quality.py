"""Known-answer checks through the graph. All documents and search hits are test fixtures."""

import pandas as pd
import pytest

from app.assistant import RESEARCH_MODES
from src.agents import specialists
from src.state import create_initial_state
from src.tools import rag
from src.tools.academic_search import AcademicPaper
from src.tools.web_search import WebSearchResult
from src.workflow import build_workflow


@pytest.fixture
def data(tmp_path):
    file = tmp_path / "trial.csv"
    file.write_text("latency,accuracy\n10,0.8\n20,\n30,1.0\n", encoding="utf-8")
    return file


@pytest.fixture
def local_index(monkeypatch, embedder):
    monkeypatch.setattr(rag, "SentenceTransformerEmbeddings", lambda: embedder)


def ask(query, *files, mode="Files only", history=None):
    preset = RESEARCH_MODES[mode]
    state = create_initial_state(
        query,
        uploaded_documents=[
            {"file_name": p.name, "file_path": str(p), "file_type": p.suffix[1:]} for p in files
        ],
        conversation_history=history,
        allowed_agents=preset["agents"],
        max_iterations=preset["passes"],
    )
    return build_workflow().invoke(state)


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("What is the average latency?", "mean of latency in trial.csv is 20.0."),
        ("What is the median latency?", "median of latency in trial.csv is 20.0."),
        ("What is the minimum latency?", "min of latency in trial.csv is 10.0."),
        ("What is the maximum latency?", "max of latency in trial.csv is 30.0."),
        ("What is the standard deviation of latency?", "std of latency in trial.csv is 10.0."),
        ("What is the count of accuracy?", "count of accuracy in trial.csv is 2."),
        ("How many rows and columns are in my uploaded dataset?", "3 rows and 2 columns"),
        ("How many missing values in accuracy?", "accuracy in trial.csv has 1 missing"),
        ("What is the correlation between latency and accuracy?", "in trial.csv is 1.0."),
    ],
)
def test_single_statistic_has_one_answer_and_a_citation(data, question, answer):
    result = ask(question, data)
    claims = result["verified_claims"]
    assert len(claims) == 1 and answer in claims[0]["claim"]
    assert claims[0]["source_ids"] == ["data_1_trial"]
    assert f"{claims[0]['claim']} [data_1_trial]" in result["final_answer"]
    assert result["research_iteration"] == 0


def test_followup_uses_the_previous_question_but_computes_from_the_current_excel(data):
    xlsx = data.with_suffix(".xlsx")
    pd.read_csv(data).to_excel(xlsx, index=False)
    history = [
        {"role": "user", "content": "What is the mean latency?"},
        {"role": "assistant", "content": "The previously reported latency was 999."},
    ]
    result = ask("What about the maximum?", xlsx, history=history)
    assert [c["claim"] for c in result["verified_claims"]] == [
        "The max of latency in trial.xlsx is 30.0."
    ]
    assert "999" not in result["final_answer"]


def test_unrelated_column_and_invalid_file_do_not_generate_an_answer(data):
    missing = ask("What is the mean temperature?", data)
    assert not missing["verified_claims"] and "No verified findings" in missing["final_answer"]
    data.write_bytes(b"")
    broken = ask("What is the mean latency?", data)
    assert not broken["verified_claims"] and broken["completion_status"] == "failed"


def test_document_summary_and_disagreement_with_same_filename(tmp_path, local_index):
    left = tmp_path / "notes.txt"
    right = tmp_path / "other" / left.name
    right.parent.mkdir()
    left.write_text("Turbine output was 42 kW.", encoding="utf-8")
    right.write_text("Turbine output was 52 kW.", encoding="utf-8")
    summary = ask("What are the main findings in my uploaded document?", left)
    assert summary["verified_claims"][0]["claim"] == "Turbine output was 42 kW."
    result = ask("Where do the uploaded documents agree or disagree?", left, right)
    ids = {s["source_id"] for s in result["sources"]}
    assert len(ids) == 2 and len(result["verified_claims"]) == 2
    assert set(result["contradictions"][0]["conflicting_source_ids"]) == ids
    assert result["completion_status"] == "degraded"
    assert "Conflicting measurements" in result["final_answer"]
    right.write_text("Turbine output was 52 MW.", encoding="utf-8")
    assert not ask("What was the turbine output?", left, right)["contradictions"]


@pytest.mark.parametrize("mode", ["All sources", "Web & papers", "Quick overview"])
def test_research_modes_ground_results_in_selected_sources(
    mode, tmp_path, data, local_index, monkeypatch
):
    doc = tmp_path / "notes.md"
    doc.write_text("The observed mean latency was 20 ms.", encoding="utf-8")
    paper = AcademicPaper(source_id="p", title="Test study", abstract="Mean latency was 20 ms.")
    hit = WebSearchResult(
        source_id="w",
        title="Test lab",
        url="https://example.org",
        content="The mean latency was 20 ms.",
    )
    monkeypatch.setattr(specialists, "search_academic", lambda *a, **kw: ([paper], []))
    monkeypatch.setattr(specialists, "search_duckduckgo", lambda *a, **kw: [hit])
    result = ask(
        "Compare mean latency in my uploaded benchmark dataset with published papers.",
        data,
        doc,
        mode=mode,
    )
    expected = {"academic", "web"}
    if mode != "Web & papers":
        expected.update(["dataset", "document"])
    assert {s["type"] for s in result["sources"]} == expected
    assert len(result["verified_claims"]) == len(expected)
    for source in result["sources"]:
        assert f"[{source['source_id']}]" in result["final_answer"]
    assert bool(result["comparison_gap"]) == (mode == "Web & papers")
    assert result["research_iteration"] <= RESEARCH_MODES[mode]["passes"]


@pytest.mark.parametrize("model_omits_values", [False, True])
def test_incomplete_benchmark_keeps_both_means(data, monkeypatch, model_omits_values):
    if model_omits_values:
        from src.agents import verification

        assessment = verification.VerificationSchema(evidence_sufficient=False)
        monkeypatch.setattr(
            verification,
            "assess_passages",
            lambda *args: (assessment, {"agent": "verification", "status": "completed"}),
        )
    result = ask(
        "Compare mean latency and accuracy in my uploaded Mistral 7B benchmark dataset "
        "with published results for Mistral 7B. Cite sources and flag missing units "
        "or experimental conditions.",
        data,
    )
    assert {c["claim"] for c in result["verified_claims"]} == {
        "The mean of latency in trial.csv is 20.0.",
        "The mean of accuracy in trial.csv is 0.9.",
    }
    assert "No matching paper" in result["comparison_gap"]
    assert "missing values" not in result["final_answer"]


def test_broad_benchmark_request_needs_a_measurement_from_a_paper(data, monkeypatch):
    paper = AcademicPaper(
        source_id="p", title="Example", abstract="This benchmark dataset evaluates Mistral 7B."
    )
    monkeypatch.setattr(specialists, "search_academic", lambda *a, **kw: ([paper], []))
    monkeypatch.setattr(specialists, "search_duckduckgo", lambda *a, **kw: [])
    question = (
        "Analyze my uploaded machine learning benchmark dataset, compare its results with "
        "published research, identify contradictory findings and generate a cited report."
    )
    result = ask(question, data, mode="All sources")
    assert len(result["verified_claims"]) == 2
    assert "No matching paper" in result["comparison_gap"]
    assert "mean of accuracy" in result["final_answer"] and "[p]" not in result["final_answer"]
    paper.abstract = "The benchmark mean accuracy was 0.9."
    complete = ask(question, data, mode="All sources")
    assert not complete["comparison_gap"]
    assert "[p]" in complete["final_answer"] and "[data_1_trial]" in complete["final_answer"]
