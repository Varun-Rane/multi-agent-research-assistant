"""Known-answer checks through the graph. All documents and search hits are test fixtures."""

from datetime import date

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


@pytest.fixture
def trials(tmp_path):
    path = tmp_path / "trials.csv"
    path.write_text("model,latency\nAlpha,10\nAlpha,20\nBeta,60\n", encoding="utf-8")
    return path


def test_mean_for_one_model_uses_matching_rows_only(trials):
    result = ask("What is the mean latency for model Alpha?", trials)
    profile = result["data_analysis_results"][0]
    assert profile["numeric_summary"]["latency"]["mean"] == 15
    assert profile["row_count"] == 2 and profile["total_rows"] == 3
    (claim,) = result["verified_claims"]
    assert "model = Alpha" in claim["claim"] and "15.0" in claim["claim"]
    assert claim["source_ids"] == ["data_1_trials"]
    assert f"{claim['claim']} [data_1_trials]" in result["final_answer"]
    assert "30.0" not in result["final_answer"]


def test_unknown_group_never_returns_the_overall_mean(trials):
    result = ask("What is the mean latency for model Gamma?", trials)
    assert not result["verified_claims"]
    assert result["current_route"] != "sufficient"
    assert "No rows match" in result["final_answer"]
    assert "30.0" not in result["final_answer"]


def test_group_means_keep_their_own_citations(trials):
    result = ask("Show mean latency by model", trials)
    alpha, beta = result["verified_claims"]
    assert "Alpha" in alpha["claim"] and "15.0" in alpha["claim"]
    assert "Beta" in beta["claim"] and "60.0" in beta["claim"]
    assert alpha["source_ids"] != beta["source_ids"]
    assert {c["source_ids"][0] for c in (alpha, beta)} == {
        s["source_id"] for s in result["sources"]
    }
    assert not result["contradictions"]


@pytest.mark.parametrize("selector", ["for Alpha", 'where Model = "ALPHA"', "for model is alpha"])
def test_exact_filters_work_on_excel_and_do_not_match_prefixes(tmp_path, selector):
    path = tmp_path / "performance.xlsx"
    pd.DataFrame({"model": ["Alpha", "Alpha XL"], "latency": [12, 50]}).to_excel(path, index=False)
    result = ask(f"What is the average latency {selector}?", path)
    (claim,) = result["verified_claims"]
    assert "12.0" in claim["claim"] and "Alpha XL" not in result["final_answer"]
    assert result["data_analysis_results"][0]["row_count"] == 1


def test_ambiguous_value_and_invalid_filters_do_not_guess(trials):
    trials.write_text("model,team,latency\nAlpha,Blue,15\nBeta,Alpha,60\n", encoding="utf-8")
    ambiguous = ask("Mean latency for Alpha", trials)
    assert "multiple columns" in ambiguous["final_answer"]
    assert not ambiguous["verified_claims"]
    for query in ["Mean latency by colour", "Mean latency where model != Alpha"]:
        result = ask(query, trials)
        assert not result["verified_claims"] and not result["data_analysis_results"]
    exact = ask("Mean latency where team = Alpha", trials)
    assert "60.0" in exact["verified_claims"][0]["claim"]


def test_scoped_followup_uses_fresh_data_and_can_change_groups(trials):
    previous = [
        {"role": "user", "content": "What is the mean latency for model Alpha?"},
        {"role": "assistant", "content": "An earlier result was 999."},
    ]
    result = ask("What about the maximum?", trials, history=previous)
    assert "20.0" in result["verified_claims"][0]["claim"]
    assert "999" not in result["final_answer"]
    maximum = ask("What is the maximum?", trials, history=previous)
    assert "20.0" in maximum["verified_claims"][0]["claim"]
    previous.append({"role": "user", "content": "What about the maximum?"})
    result = ask("What about model Beta?", trials, history=previous)
    assert "max of latency" in result["verified_claims"][0]["claim"]
    assert "60.0" in result["verified_claims"][0]["claim"]
    overall = ask("What is the overall mean latency?", trials, history=previous)
    assert "30.0" in overall["verified_claims"][0]["claim"]


def test_local_group_request_uses_no_model_or_external_search(trials, monkeypatch):
    from src.agents import planning, report, verification

    def unexpected(*args, **kwargs):
        pytest.fail("A local statistic must not need remote services")

    for module in (planning, report, verification):
        monkeypatch.setattr(module, "invoke_agent_llm", unexpected)
    monkeypatch.setattr(specialists, "search_academic", unexpected)
    monkeypatch.setattr(specialists, "search_duckduckgo", unexpected)
    result = ask("Compare mean latency by model", trials, mode="All sources")
    assert result["completion_status"] == "completed"
    assert [task["agent"] for task in result["research_plan"]] == ["data_analysis"]
    assert len(result["verified_claims"]) == 2


def test_group_limit_does_not_silently_drop_rows(trials):
    trials.write_text("model,latency\n" + "".join(f"M{i},{i}\n" for i in range(21)))
    result = ask("What is the mean latency per model?", trials)
    assert "More than 20 groups" in result["final_answer"]
    assert not result["verified_claims"]


def test_missing_observations_and_one_row_are_not_zero_variance(trials):
    trials.write_text("model,latency\nAlpha,10\nAlpha,\nBeta,60\n", encoding="utf-8")
    result = ask("Mean latency for model Alpha", trials)
    summary = result["data_analysis_results"][0]["numeric_summary"]["latency"]
    assert summary["count"] == 1 and summary["mean"] == 10
    assert "std" not in summary
    result = ask("Standard deviation of latency for model Alpha", trials)
    assert not result["verified_claims"]


def test_filtered_benchmark_still_uses_publications(trials, monkeypatch):
    paper = AcademicPaper(source_id="paper", title="Study", abstract="Mean latency was 15 ms.")
    monkeypatch.setattr(specialists, "search_academic", lambda *args, **kw: ([paper], []))
    monkeypatch.setattr(specialists, "search_duckduckgo", lambda *args, **kw: [])
    result = ask(
        "Compare mean latency for model Alpha in my uploaded benchmark dataset "
        "with published results.",
        trials,
        mode="All sources",
    )
    assert not result["comparison_gap"]
    assert "model = Alpha" in result["final_answer"]
    assert "[paper]" in result["final_answer"] and "[data_1_trials]" in result["final_answer"]
    assert "30.0" not in result["final_answer"]
    paper.abstract = "Mean latency for model Beta was 30 ms."
    wrong = ask(result["user_query"], trials, mode="All sources")
    assert "No matching paper" in wrong["comparison_gap"]
    assert "30 ms" not in wrong["final_answer"]


def test_filter_value_is_not_a_second_metric(trials):
    trials.write_text("model,latency\nMax,10\nMax,20\nAlpha,60\n", encoding="utf-8")
    result = ask("What is the mean latency for model Max?", trials)
    (claim,) = result["verified_claims"]
    assert "mean of latency" in claim["claim"] and "15.0" in claim["claim"]


def test_paper_question_does_not_become_a_dataset_filter():
    from src.tools.dataset_queries import dataset_request

    _, kind, _ = dataset_request("Find papers by the original authors", [])
    assert not kind


def test_only_the_requested_model_can_support_a_document_answer(tmp_path, local_index):
    note = tmp_path / "notes.txt"
    note.write_text(
        "The mean latency for model Beta was 60 ms.\nThe mean latency for model Alpha was 15 ms.",
        encoding="utf-8",
    )
    other = tmp_path / "other.md"
    other.write_text("The mean latency for model Beta was 70 ms.", encoding="utf-8")
    result = ask("What was the mean latency for model Alpha?", note, other)
    assert [c["claim"] for c in result["verified_claims"]] == [
        "The mean latency for model Alpha was 15 ms."
    ]
    assert "60 ms" not in result["final_answer"] and "70 ms" not in result["final_answer"]
    missing = ask("What was the mean latency for model Gamma?", note, other)
    assert not missing["verified_claims"]
    assert "No verified findings" in missing["final_answer"]


def test_model_name_without_the_requested_measurement_is_insufficient(tmp_path, local_index):
    note = tmp_path / "models.txt"
    note.write_text(
        "Model Alpha was tested. The mean latency for model Beta was 60 ms.", encoding="utf-8"
    )
    result = ask("What was the mean latency for model Alpha?", note)
    assert not result["verified_claims"]
    assert "60 ms" not in result["final_answer"]


def test_compare_documents_keeps_agreement_and_disagreement(tmp_path, local_index):
    left, right = tmp_path / "first.txt", tmp_path / "second.md"
    common = "Both tests used eight workers."
    left.write_text(f"{common} Mean latency was 15 ms.", encoding="utf-8")
    right.write_text(f"{common} Mean latency was 24 ms.", encoding="utf-8")
    question = "Where do the uploaded documents agree or disagree?"
    result = ask(question, left, right)
    by_text = {c["claim"]: c["source_ids"] for c in result["verified_claims"]}
    assert len(by_text) == 3
    assert set(by_text[common]) == {s["source_id"] for s in result["sources"]}
    assert result["final_answer"].count(common) == 1
    assert len(result["contradictions"]) == 1
    assert "15 ms" in result["final_answer"] and "24 ms" in result["final_answer"]
    incomplete = ask(question, left)
    assert incomplete["current_route"] != "sufficient"
    assert "two different documents" in incomplete["final_answer"]
    assert len(incomplete["research_plan"]) == 1

    focused = ask("Compare latency in these two documents", left, right)
    assert len(focused["verified_claims"]) == 2
    assert common not in focused["final_answer"]
    assert len(focused["contradictions"]) == 1


def test_document_followup_uses_only_the_requested_model_and_current_file(tmp_path, local_index):
    path = tmp_path / "measurements.md"
    path.write_text(
        "# Model Beta\nMaximum latency was 60 ms.\n# Model Alpha\nMaximum latency was 20 ms.",
        encoding="utf-8",
    )
    history = [
        {"role": "user", "content": "What was the mean latency for model Alpha?"},
        {"role": "assistant", "content": "The old result was 999."},
    ]
    result = ask("What about the maximum?", path, history=history)
    (claim,) = result["verified_claims"]
    assert "Alpha" in claim["claim"] and "20 ms" in claim["claim"]
    assert "60 ms" not in result["final_answer"] and "999" not in result["final_answer"]
    path.write_text("# Model Alpha\nMaximum latency for model Beta was 60 ms.", encoding="utf-8")
    assert not ask("What about the maximum?", path, history=history)["verified_claims"]


def test_search_snippets_and_paper_titles_are_only_leads(monkeypatch):
    statement = "Turbine output was 42 kW."
    hit = WebSearchResult(
        source_id="w", title="Test lab", url="https://example.org", snippet=statement
    )
    paper = AcademicPaper(source_id="p", title=statement)
    monkeypatch.setattr(specialists, "search_academic", lambda *a, **kw: ([paper], []))
    monkeypatch.setattr(specialists, "search_duckduckgo", lambda *a, **kw: [hit])

    result = ask("What was turbine output?", mode="Web & papers")
    assert {s["source_id"] for s in result["sources"]} == {"p", "w"}
    assert not result["web_evidence"] and not result["academic_evidence"]
    assert not result["verified_claims"]
    report = result["final_answer"]
    assert "42 kW" not in report and "[w]" not in report and "[p]" not in report
    assert "snippet" in report.lower() and "abstract" in report.lower()


def test_web_and_academic_results_cannot_substitute_a_different_model(monkeypatch):
    wrong = "The mean latency for model Beta was 60 ms."
    correct = "The mean latency for model Alpha was 15 ms."
    hit = WebSearchResult(source_id="w", title="Test lab", url="https://example.org", content=wrong)
    paper = AcademicPaper(source_id="p", title="Study", abstract=f"{wrong} {correct}")
    monkeypatch.setattr(specialists, "search_academic", lambda *a, **kw: ([paper], []))
    monkeypatch.setattr(specialists, "search_duckduckgo", lambda *a, **kw: [hit])

    result = ask("What was the mean latency for model Alpha?", mode="Web & papers")
    (claim,) = result["verified_claims"]
    assert claim["claim"] == correct and claim["source_ids"] == ["p"]
    assert "60 ms" not in result["final_answer"]


def test_short_document_followup_searches_for_the_previous_measurement():
    from src.agents.planning import document_question

    state = create_initial_state(
        "What about the maximum?",
        conversation_history=[
            {"role": "user", "content": "What was the average latency?"},
            {"role": "assistant", "content": "Previously observed 999 ms."},
        ],
    )
    assert document_question(state) == "What was the maximum latency"


@pytest.mark.parametrize(
    ("other", "conflict", "explanation"),
    [
        ("The average latency is 0.02 s.", False, "same value"),
        ("Mean latency was 20000 µs.", False, "same value"),
        ("Mean latency was 0.025 s.", True, "Conflicting measurements"),
        ("Mean latency was 25.", False, "missing unit"),
        ("Mean latency was 25 kW.", False, "different units"),
        ("Median latency was 25 ms.", False, "No direct match"),
        ("Mean latency was 25 ms at batch size 32.", False, "No direct match"),
    ],
)
def test_comparing_measurements_preserves_original_units(
    tmp_path, local_index, other, conflict, explanation
):
    left, right = tmp_path / "left.txt", tmp_path / "right.txt"
    left.write_text("Mean latency was 20 ms.", encoding="utf-8")
    right.write_text(other, encoding="utf-8")
    result = ask("Compare latency in both documents", left, right)
    assert bool(result["contradictions"]) == conflict
    report = result["final_answer"]
    assert explanation in report and "20 ms" in report and other in report
    if explanation == "missing unit" or other.startswith("Median"):
        assert report.count("Mean latency was 20 ms") == 1
        assert "(p. 1) · Page 1" not in report
        assert all(f"[{s['source_id']}]" in report for s in result["sources"])
    if "unit" in explanation:
        assert result["current_route"] == "needs_more_research"
        assert explanation in result["verification_gap"]
    if explanation == "No direct match":
        assert result["current_route"] == "needs_more_research"
    elif not conflict:
        note = result["comparison_notes"][0]
        assert all(f"[{s['source_id']}]" in note for s in result["sources"])


def test_benchmark_compares_explicit_column_units_with_an_abstract(data, monkeypatch):
    data.write_text("latency_ms\n10\n30\n", encoding="utf-8")
    paper = AcademicPaper(source_id="paper", title="Study", abstract="Mean latency was 0.02 s.")
    monkeypatch.setattr(specialists, "search_academic", lambda *a, **kw: ([paper], []))
    monkeypatch.setattr(specialists, "search_duckduckgo", lambda *a, **kw: [])
    query = "Compare mean latency in my uploaded benchmark dataset with published results."
    result = ask(query, data, mode="All sources")
    assert not result["comparison_gap"] and not result["contradictions"]
    assert "same value" in result["final_answer"]
    assert "[paper]" in result["final_answer"] and "[data_1_trial]" in result["final_answer"]
    data.write_text("latency\n10\n30\n", encoding="utf-8")
    limited = ask(query, data, mode="All sources")
    assert "missing unit" in limited["final_answer"]
    assert "same value" not in limited["final_answer"] and not limited["contradictions"]


@pytest.mark.parametrize(
    ("second", "expected", "status"),
    [
        ("Mean latency was 0.02 s.", "same value", "completed"),
        ("Mean latency was 0.025 s.", "Conflicting measurements", "degraded"),
        ("Mean latency was 20.", "missing unit", "degraded"),
        ("Median latency was 25 ms.", "different statistics", "degraded"),
    ],
)
def test_simple_document_comparisons_use_the_original_quotes_without_model_calls(
    tmp_path, local_index, monkeypatch, second, expected, status
):
    from src.agents import critic, planning, report, verification

    left, right = tmp_path / "first.txt", tmp_path / "second.txt"
    first = "Mean latency was 20 ms."
    left.write_text(first, encoding="utf-8")
    right.write_text(second, encoding="utf-8")

    # A model may paraphrase both readings or mark an exact unitless quote as partial.
    def unexpected(*args, **kwargs):
        pytest.fail("Simple file measurements must be compared directly.")

    for module in (critic, planning, report, verification):
        monkeypatch.setattr(module, "invoke_agent_llm", unexpected)

    result = ask("Compare latency in both documents.", left, right)
    assert {c["claim"] for c in result["verified_claims"]} == {first, second}
    assert not result["comparison_gap"] and not result["unsupported_claims"]
    assert expected in result["final_answer"]
    assert result["completion_status"] == status
    assert result["research_iteration"] == 0


def test_unrelated_document_does_not_supply_a_missing_measurement(tmp_path, local_index):
    doc = tmp_path / "test.txt"
    doc.write_text("Mean latency was 20 ms.", encoding="utf-8")
    result = ask("What is the maximum accuracy of the model?", doc)
    assert not result["verified_claims"]
    assert "20 ms" not in result["final_answer"]


def test_method_questions_retrieve_the_procedure_and_cite_each_paper(tmp_path, local_index):
    import pymupdf

    left, right = tmp_path / "first.pdf", tmp_path / "second.pdf"
    for path, method in [
        (left, "We interviewed 20 participants\nabout their travel habits."),
        (right, "We randomly assigned 40 participants to two groups."),
    ]:
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((50, 50), "This paper is organized into four chapters.")
            pdf.new_page().insert_text((50, 50), "Methods\n" + method)
            pdf.save(path)

    result = ask("Explain the methodology in this uploaded research paper.", left)
    assert [c["claim"] for c in result["verified_claims"]] == [
        "We interviewed 20 participants about their travel habits."
    ]
    assert "first.pdf (p. 2)" in result["final_answer"]
    query = "Compare the methodologies of these two uploaded research papers."
    result = ask(query, left, right)
    assert not result["comparison_gap"] and not result["verification_gap"]
    assert len(result["research_plan"]) == 1
    sources = {s["source_id"]: s["title"] for s in result["sources"]}
    assert {sources[c["source_ids"][0]] for c in result["verified_claims"]} == {
        "first.pdf (p. 2)",
        "second.pdf (p. 2)",
    }
    assert "No direct match" not in result["final_answer"]
    assert "two different documents" in ask(query, left)["comparison_gap"]


def test_limitation_followup_uses_the_topic_but_only_new_evidence(monkeypatch):
    queries = []
    history = [
        {
            "role": "user",
            "content": "Conduct a literature review of hybrid retrieval techniques in RAG.",
        },
        {"role": "assistant", "content": "The old unsupported answer mentioned private-text."},
    ]
    relevant = "Hybrid retrieval requires tuning the balance of sparse and dense scores."
    paper = AcademicPaper(source_id="p", title="Evaluation", abstract=relevant)
    other = AcademicPaper(
        source_id="q", title="Unrelated", abstract="Image retrieval requires large datasets."
    )

    def search(query, **kwargs):
        queries.append(query)
        return [paper, other], []

    monkeypatch.setattr(specialists, "search_academic", search)
    monkeypatch.setattr(specialists, "search_duckduckgo", lambda *a, **kw: [])
    question = "Explain its limitations in more detail."
    result = ask(question, mode="Web & papers", history=history)
    assert "hybrid retrieval" in queries[0].lower()
    assert "private-text" not in str(queries)
    assert [c["claim"] for c in result["verified_claims"]] == [relevant]
    assert result["user_query"] == question
    assert "Limitations of hybrid retrieval techniques in RAG" in result["final_answer"]
    assert "private-text" not in result["final_answer"]
    assert not ask(question, mode="Web & papers")["verified_claims"]


def test_benchmark_csv_without_my_or_uploaded_keeps_computed_values(data, monkeypatch):
    monkeypatch.setattr(specialists, "search_academic", lambda *a, **kw: ([], []))
    monkeypatch.setattr(specialists, "search_duckduckgo", lambda *a, **kw: [])
    result = ask(
        "Analyse this benchmark CSV and compare it with published research.",
        data,
        mode="All sources",
    )
    assert len(result["verified_claims"]) == 2
    assert "No matching paper" in result["comparison_gap"]


def test_blog_search_uses_the_subject_and_retries_off_topic_results(monkeypatch):
    calls = []
    unrelated = AcademicPaper(
        source_id="physics",
        title="Gravitational waves",
        abstract="A detailed report on forces and triggers in the air detector.",
    )

    def web(query, **kwargs):
        calls.append(("web", query))
        if query == "Silver Lake Railway":
            return []
        return [
            WebSearchResult(
                source_id="archive",
                title="Railway archive",
                url="https://example.org/archive",
                content="Silver Lake Railway opened its first passenger service in 1912. "
                "Silver Lake Railway connected the harbour to three mining towns.",
            ),
            WebSearchResult(
                source_id="museum",
                title="Museum",
                url="https://example.org/museum",
                content="Silver Lake Railway restored the station building in 1984. "
                "Silver Lake Railway now operates a museum at the old depot.",
            ),
        ]

    def papers(query, **kwargs):
        calls.append(("academic", query))
        return [unrelated], []

    monkeypatch.setattr(specialists, "search_duckduckgo", web)
    monkeypatch.setattr(specialists, "search_academic", papers)
    result = ask(
        "Prepare a detailed blog report on the topic of Silver Lake Railway", mode="Web & papers"
    )
    searches = [query for agent, query in calls if agent == "web"]
    assert len(searches) == 2 and searches[0] == "Silver Lake Railway"
    assert "Silver Lake Railway" in searches[1] and searches[0] != searches[1]
    assert ("academic", "Silver Lake Railway") in calls
    assert len(result["verified_claims"]) == 4
    article = result["final_answer"]
    assert article.startswith("# Silver Lake Railway")
    assert "1912" in article and "1984" in article
    assert "## References" in article and "[archive]" in article and "[museum]" in article
    assert "physics" not in article and "## Verified findings" not in article
    assert result["research_iteration"] == 1


def test_empty_blog_explains_why_and_does_not_publish_a_template(monkeypatch):
    hit = WebSearchResult(
        source_id="other",
        title="Transatlantic history",
        url="https://example.org",
        content="The Royal Air Force published a detailed report on aviation history.",
    )
    monkeypatch.setattr(specialists, "search_duckduckgo", lambda *a, **kw: [hit])
    monkeypatch.setattr(specialists, "search_academic", lambda *a, **kw: ([], []))
    result = ask(
        "Prepare a detailed blog report on the topic of Indian Air Force", mode="Web & papers"
    )
    assert not result["verified_claims"] and result["completion_status"] != "completed"
    answer = result["final_answer"]
    assert "Indian Air Force" in answer and "No article" in answer
    assert "## Verified findings" not in answer and "## References" not in answer
    assert "[other]" not in answer and "No external or document sources" not in answer


def test_article_retries_timeout_and_empty_search_within_budget(monkeypatch):
    calls = []

    def search(query, **kwargs):
        calls.append(query)
        if len(calls) == 1:
            raise TimeoutError()
        if len(calls) == 2:
            return []
        return [
            WebSearchResult(
                source_id="museum",
                title="Railway museum",
                url="https://example.org/museum",
                content="Silver Lake Railway opened its first passenger service in 1912. "
                "Name two towns that Silver Lake Railway served.",
            )
        ]

    monkeypatch.setattr(specialists, "search_duckduckgo", search)
    monkeypatch.setattr(specialists, "search_academic", lambda *a, **kw: ([], []))
    result = ask("Write a blog about Silver Lake Railway.", mode="Web & papers")
    assert len(set(calls)) == len(calls) == 3
    assert result["completion_status"] == "degraded"
    assert len(result["verified_claims"]) == 1
    assert "1912" in result["final_answer"] and "Name two towns" not in result["final_answer"]
    assert "Too little evidence" in result["final_answer"]


def test_article_abbreviation_requires_a_definition_in_the_same_source():
    from src.agents.verification import article_passages

    subject = "the Silver Lake Railway"
    definition = "The Silver Lake Railway (SLR) once ran passenger trains."
    detail = "The SLR opened a second station near the port."
    assert article_passages(subject, [detail]) == []
    assert article_passages(subject, [definition, detail]) == [definition, detail]


@pytest.mark.parametrize("recent", [True, False])
def test_brief_history_to_current_keeps_subject_and_checks_each_period(monkeypatch, recent):
    year = date.today().year
    searches = []
    unrelated = WebSearchResult(
        source_id="roads",
        title="Crossing Indian roads",
        url="https://example.org/roads",
        content="The transport study considers Indian roads and traffic safety.",
    )
    history = WebSearchResult(
        source_id="archive",
        title="Indian Air Force history",
        url="https://example.org/history",
        content="The Indian Air Force (IAF) was established in 1932. "
        "The IAF changed its name in 1950. "
        "The IAF supported troops during the Kargil conflict in 1999.",
    )
    other = WebSearchResult(
        source_id="other",
        title="Anniversary",
        url="https://example.org/anniversary",
        content="The Indian Air Force celebrated its anniversary in 2024.",
    )

    def web(query, **kwargs):
        searches.append(query)
        assert kwargs["topic"] == "Indian Air Force"
        if str(year) not in query:
            return [history, other, unrelated]
        return [
            WebSearchResult(
                source_id="academy",
                title="Graduation",
                url="https://example.org/graduation",
                snippet=f"Indian Air Force cadets graduated in {year}.",
                content=f"The Indian Air Force commissioned flight cadets in {year}."
                if recent
                else f"The Indian Air Force plans to hold a ceremony in {year}.",
            )
        ]

    def papers(query, **kwargs):
        assert query == "Indian Air Force"
        return [
            AcademicPaper(
                source_id="physics",
                title="Air pressure",
                abstract="The measurements of air pressure and force were taken in a lab.",
            )
        ], []

    monkeypatch.setattr(specialists, "search_duckduckgo", web)
    monkeypatch.setattr(specialists, "search_academic", papers)
    result = ask(
        "Generate a brief report on Indian Air Force from its history, milestones to the current",
        mode="Web & papers",
    )
    assert result["structured_query"]["brief"] and result["structured_query"]["timeline"]
    assert len(searches) > 1 and all("Indian Air Force" in q for q in searches)
    assert str(year) in searches[1]
    assert not {"roads", "physics"} & {s["source_id"] for s in result["sources"]}
    report = result["final_answer"]
    assert report.startswith("# Indian Air Force") and "History and milestones" in report
    assert "1932" in report and "## Verified findings" not in report
    if recent:
        assert result["current_route"] == "sufficient"
        assert "Recent developments" in report and f"in {year}." in report and "[academy]" in report
        assert len(searches) == 2 and not result["verification_gap"]
        assert any(str(year) in c["claim"] for c in result["verified_claims"][:3])
    else:
        assert result["current_route"] == "needs_more_research"
        assert "Current status remains unconfirmed" in report
        assert "Recent developments" not in report and "plans to" not in report
        assert len(searches) == 3


def test_brief_timeline_preserves_a_late_update_and_uses_files_only(
    monkeypatch, local_index, tmp_path
):
    def reject(*args, **kwargs):
        raise AssertionError("Files only must not use public sources.")

    monkeypatch.setattr(specialists, "search_duckduckgo", reject)
    monkeypatch.setattr(specialists, "search_academic", reject)
    file = tmp_path / "railway.txt"
    year = date.today().year
    lines = [
        f"Silver Lake Railway opened a new passenger service in {y}." for y in range(1912, 1925)
    ]
    lines.append(f"Silver Lake Railway reopened the harbour station in {year}.")
    file.write_text(" ".join(lines), encoding="utf-8")
    result = ask("Write a short report about Silver Lake Railway from its origins to today.", file)
    assert result["structured_query"]["article_topic"] == "Silver Lake Railway"
    assert all(t["agent"] == "knowledge" for t in result["research_plan"])
    report = result["final_answer"]
    assert "1912" in report and f"in {year}." in report
    assert report.count("“") <= 4


def test_timeline_excludes_paper_topics_and_retries_for_actual_events(monkeypatch):
    papers = [
        AcademicPaper(
            source_id="study",
            title="Health camps",
            abstract="This article evaluates screening in Silver Lake Railway since 2012.",
        ),
        AcademicPaper(
            source_id="comparison",
            title="Comparison of railways",
            abstract="The 1965 strike serves as a case study of Silver Lake Railway.",
        ),
    ]
    calls = []

    def web(query, **kwargs):
        calls.append(query)
        if len(calls) < 3:
            return []
        return [
            WebSearchResult(
                source_id="archive",
                title="History of Silver Lake Railway",
                url="https://example.org/archive",
                content="Silver Lake Railway opened a station in 1901. "
                "Silver Lake Railway added a branch in 1920.",
            )
        ]

    monkeypatch.setattr(specialists, "search_duckduckgo", web)
    monkeypatch.setattr(specialists, "search_academic", lambda *a, **kw: (papers, []))
    state = ask(
        "Generate a brief report on Silver Lake Railway from its history to today",
        mode="Web & papers",
    )
    assert len(calls) == 3 and "history" in calls[-1]
    assert [s["source_id"] for s in state["sources"]] == ["archive"]
    assert len(state["verified_claims"]) == 2
    body = state["final_answer"]
    assert "1901" in body and "1920" in body
    assert "2012" not in body and "1965" not in body and "screening" not in body
    assert "Current status remains unconfirmed" in state["verification_gap"]


def test_timeline_uses_dated_events_in_papers_and_keeps_other_article_modes(monkeypatch):
    intro = "This paper reviews the history of Silver Lake Railway from 1901."
    fact = "Silver Lake Railway completed its first international journey in 1923."
    paper = AcademicPaper(source_id="archive", title="First journeys", abstract=intro + " " + fact)
    monkeypatch.setattr(specialists, "search_academic", lambda *a, **kw: ([paper], []))
    monkeypatch.setattr(specialists, "search_duckduckgo", lambda *a, **kw: [])
    result = ask(
        "Write a brief report on Silver Lake Railway from its origins to today.",
        mode="Web & papers",
    )
    assert [c["claim"] for c in result["verified_claims"]] == [fact]
    assert "1901" not in result["final_answer"]
    normal = ask("Write a blog on Silver Lake Railway", mode="Web & papers")
    assert intro in normal["final_answer"]
