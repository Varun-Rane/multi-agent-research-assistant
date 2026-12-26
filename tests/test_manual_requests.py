"""December manual prompts, a synthetic CSV and short excerpts from the public papers."""

from pathlib import Path

import pytest

from src.agents import articles, report, verification
from src.agents.scope import research_scope
from src.state import create_initial_state
from src.tools import rag
from src.workflow import build_workflow

SALES = (
    "Analyse this dataset. Calculate total recorded sales, compare sales across regions, "
    "analyse monthly sales trends, identify missing values, and provide relevant visualizations."
)
PAPER = (
    "Explain the methodology proposed in this research paper, including the model architecture, "
    "retrieval mechanism, generation process, training approach, differences between "
    "RAG-Sequence and RAG-Token, and limitations. Provide page-specific citations."
)
COMPARE = (
    "Compare the methodologies of the two uploaded research papers. Explain their research "
    "objectives, architectures, retrieval approaches, training methods, evaluation methodologies, "
    "key differences, similarities and limitations. Provide a comparison table and "
    "document-specific page citations."
)
CSV = Path(__file__).resolve().parents[1] / "research_quality_pack/fixtures/sales.csv"


def run(question, *files):
    state = create_initial_state(
        question,
        uploaded_documents=[dict(file_path=str(p), file_name=p.name) for p in files],
        allowed_agents=["knowledge", "data_analysis"],
        max_iterations=1,
    )
    result = build_workflow().invoke(state)
    assert not result["errors"]
    return result


@pytest.fixture
def papers(tmp_path, monkeypatch, embedder):
    monkeypatch.setattr(rag, "SentenceTransformerEmbeddings", lambda: embedder)
    # Public passages from arXiv:2005.11401v4 pp. 2–3 and 2004.04906v3 pp. 2–3.
    # Leave out limitations so the critic has a specific unsatisfied objective.
    pages = {
        "first.pdf": {
            2: "We combine a pre-trained retriever (Query Encoder + Document Index) with a "
            "pre-trained seq2seq model (Generator) and fine-tune end-to-end.",
            3: "To train the retriever and generator end-to-end, we treat the retrieved document "
            "as a latent variable. In one approach, RAG-Sequence, the model uses the same document "
            "to predict each target token. The second approach, RAG-Token, can predict each target "
            "token based on a different document.",
        },
        "second.pdf": {
            3: "At run-time, DPR applies a different encoder EQ(·) that maps the input question "
            "to a d-dimensional vector, and retrieves k passages of which vectors are the closest "
            "to the question vector."
        },
    }

    def load(path):
        return [
            rag.LoadedDocumentPage(text, dict(file_name=path.name, file_path=str(path), page=i))
            for i, text in pages[path.name].items()
        ]

    monkeypatch.setattr(rag, "load_document", load)
    files = [tmp_path / name for name in pages]
    for path in files:
        path.touch()
    return files


def test_sales_answer_and_visualizations():
    result = run(SALES, CSV)
    assert set(result["structured_query"]["objectives"]) == {
        "total",
        "by region",
        "by month",
        "trend",
        "missing values",
        "visualization",
    }
    assert result["current_route"] == "sufficient"
    assert all(r["status"] in {"delivered", "supported"} for r in result["objective_status"])
    for text in (
        "1000",
        "North 550",
        "South 450",
        "Jan 300",
        "Feb 400",
        "Mar 300",
        "mean recorded sales is 200",
        "1 missing value (Mar, South)",
        "rose then fell",
    ):
        assert text.casefold() in result["answer"].casefold()
    profile = result["data_analysis_results"][0]
    assert [r["value"] for r in profile["charts"]["by month"]["rows"]] == [300, 400, 300]
    assert [r["value"] for r in profile["charts"]["by region"]["rows"]] == [550, 450]
    del profile["operations"]["total"]
    incomplete = verification.verify(result)
    assert incomplete["verified_claims"] and not incomplete["unsupported_claims"]
    assert incomplete["current_route"] != "sufficient" and "total" in incomplete["verification_gap"]


def test_missing_group_is_not_invented(tmp_path):
    data = tmp_path / "items.csv"
    data.write_text("year,cost\n2023,3\n2024,6\n", encoding="utf8")
    result = run("Show total cost, compare across stores, yearly trends and charts.", data)
    assert "2023 3" in result["answer"] and "by store" in result["verification_gap"]
    assert result["current_route"] != "sufficient"


def test_paper_objectives_refinement_and_pages(papers):
    result = run(PAPER, papers[0])
    objectives = result["structured_query"]["objectives"]
    assert set(objectives) == {
        "architecture",
        "retrieval",
        "generation",
        "training",
        "variant RAG-Token",
        "variant RAG-Sequence",
        "limitations",
        "page citations",
    }
    assert result["research_plan"][0]["expected_evidence"] == objectives
    assert result["research_plan"][-1]["expected_evidence"] == ["limitations"]
    assert "p. 3" in result["answer"] and "RAG-Token" in result["answer"]
    assert "RAG-Sequence" in result["answer"] and "p. 2" in result["answer"]
    assert "limitations" in result["verification_gap"]


def test_balanced_retrieval_comparison(papers):
    result = run(COMPARE, *papers)
    assert not result["comparison_gap"]
    assert "| Criterion | first.pdf | second.pdf |" in result["answer"]
    row = next(line for line in result["answer"].splitlines() if line.startswith("| Retrieval"))
    assert "p. 3" in row and "No supported passage" not in row
    paths = {s["source_id"]: Path(s["file_path"]).name for s in result["sources"]}
    assert {paths[s] for s in paths if s in row} == {"first.pdf", "second.pdf"}
    assert "No supported passage" in result["answer"]
    assert "evaluation" in result["verification_gap"]
    assert result["research_iteration"] == 1


def test_negative_review_overrides_keyword_coverage(monkeypatch, papers):
    result = run(PAPER, papers[0])
    review = verification.VerificationSchema(
        claims=result["verified_claims"],
        evidence_sufficient=False,
        sufficiency_reason="Architecture is supported but training and generation are missing.",
    )
    monkeypatch.setattr(
        verification, "assess_passages", lambda *a: (review, {"agent": "verification"})
    )
    check = verification.verify(result)
    event = check["agent_execution_results"][0]
    assert {"training", "generation", "limitations"} <= set(event["uncovered"])
    assert not set(event["covered"]).intersection(event["uncovered"])
    assert "architecture" in event["covered"]


def test_overview_local_rejection_preserves_other_sections(monkeypatch):
    claims = [
        "The Indian Air Force (IAF) is the air arm of the Indian Armed Forces.",
        "The Indian Air Force is the air arm of the Indian Armed Forces, tasked "
        "with securing Indian airspace.",
        "It remained Royal Indian Air Force until India became a republic in 1950.",
        "The Indian Air Force is organised into seven commands.",
    ]
    state = create_initial_state("Indian Air Force")
    state.update(
        structured_query=research_scope(state["user_query"], ["web"]),
        sources=[dict(source_id=f"s{i}", title="Public source", type="web") for i in range(4)],
        verified_claims=[dict(claim=c, source_ids=[f"s{i}"]) for i, c in enumerate(claims)],
    )
    draft = articles.Article(
        paragraphs=[
            dict(heading="Overview", text=claims[0], findings=[1]),
            dict(heading="History", text=claims[2], findings=[2]),
            dict(heading="Organization", text="There are 900 commands.", findings=[3]),
        ]
    )
    monkeypatch.setattr(
        report, "invoke_agent_llm", lambda *a, **k: (draft, dict(status="completed"))
    )
    monkeypatch.setattr(
        articles,
        "invoke_agent_llm",
        lambda *a, **k: (
            articles.SourceReview(supported_paragraphs=[1, 2]),
            dict(status="completed"),
        ),
    )
    output = report.write_report(state)
    for field in ("answer", "final_answer"):
        assert "1950" in output[field] and "seven commands" in output[field]
        assert output[field].count("air arm") == 1 and "900" not in output[field]
