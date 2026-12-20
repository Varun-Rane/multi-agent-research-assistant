"""Unit tests for all 10 specialized agents and evaluation metrics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.agents import specialists
from src.agents.critic import review
from src.agents.planning import make_plan, supervise, understand_query
from src.agents.report import write_report
from src.agents.verification import verify
from src.metrics import (
    compute_citation_validity,
    evaluate_research_run,
    evaluate_retrieval_batch,
    extract_inline_citations,
)
from src.state import create_initial_state
from src.tools import academic_search
from src.tools.academic_search import AcademicPaper
from src.tools.rag import DocumentRetriever
from src.tools.web_search import WebSearchResult


class _FakeWebProvider:
    def search(self, query: str, *, max_results: int = 5) -> list[WebSearchResult]:
        return [
            WebSearchResult(
                source_id="web_1",
                title="LangGraph Documentation",
                url="https://python.org/langgraph",
                snippet=f"Overview of {query}",
                content=f"Detailed web content for {query}",
                domain="python.org",
                credibility_score=0.85,
            ),
            WebSearchResult(
                source_id="web_low",
                title="Low Signal",
                url="http://quora.com/low",
                credibility_score=0.2,
            ),
        ]


class _FakeAcademicProvider:
    def search(self, query: str, *, max_results: int = 5) -> list[AcademicPaper]:
        return [
            AcademicPaper(
                source_id="arxiv_2401.0001",
                title="Stateful Multi-Agent Workflows",
                authors=["A. Researcher"],
                published="2025-01-15",
                year=2025,
                abstract=f"Empirical study on {query}.",
                url="https://arxiv.org/abs/2401.0001",
                venue="arXiv",
            )
        ]


def test_planning_and_supervisor_agents(tmp_path: Path) -> None:
    doc_file = tmp_path / "notes.txt"
    doc_file.write_text("RAG grounding evidence.", encoding="utf-8")
    csv_file = tmp_path / "stats.csv"
    pd.DataFrame({"x": [1, 2, 3]}).to_csv(csv_file, index=False)

    state = create_initial_state(
        "Compare LangGraph and AutoGen in 2025",
        uploaded_documents=[
            {"file_name": "notes.txt", "file_path": str(doc_file), "file_type": "txt"},
            {"file_name": "stats.csv", "file_path": str(csv_file), "file_type": "csv"},
        ],
    )
    qu_out = understand_query(state)
    state.update(qu_out)
    assert state["structured_query"]["intent"] == "comparison"
    assert state["needs_clarification"] is False

    rp_out = make_plan(state)
    state.update(rp_out)
    agents_planned = {t["agent"] for t in state["research_plan"]}
    assert {"knowledge", "data_analysis", "web", "academic"} <= agents_planned

    sup_out = supervise(state)
    assert len(sup_out["selected_agents"]) == 4


def test_specialist_verification_critic_and_report_agents(
    tmp_path: Path, embedder, monkeypatch
) -> None:
    doc_file = tmp_path / "guide.txt"
    doc_file.write_text("FAISS performs fast vector similarity search.", encoding="utf-8")
    csv_file = tmp_path / "bench.csv"
    pd.DataFrame({"latency": [12.0, 18.0]}).to_csv(csv_file, index=False)

    state = create_initial_state(
        "Evaluate FAISS vector search performance",
        uploaded_documents=[
            {"file_name": "guide.txt", "file_path": str(doc_file), "file_type": "txt"},
            {"file_name": "bench.csv", "file_path": str(csv_file), "file_type": "csv"},
        ],
    )

    monkeypatch.setattr(specialists, "search_duckduckgo", _FakeWebProvider().search)
    monkeypatch.setattr(academic_search, "search_arxiv", _FakeAcademicProvider().search)
    monkeypatch.setattr(academic_search, "search_semantic_scholar", _FakeAcademicProvider().search)
    retriever = DocumentRetriever(embedder=embedder)
    k_out = specialists.search_documents(state, retriever=retriever)
    w_out = specialists.search_web(state)
    a_out = specialists.search_papers(state)
    d_out = specialists.analyze_data(state)

    assert len(k_out["rag_evidence"]) == 1
    assert len(w_out["web_evidence"]) == 1  # low-credibility item filtered
    assert len(a_out["academic_evidence"]) == 1
    assert len(d_out["data_analysis_results"]) == 1

    state["rag_evidence"] = k_out["rag_evidence"]
    state["web_evidence"] = w_out["web_evidence"]
    state["academic_evidence"] = a_out["academic_evidence"]
    state["data_analysis_results"] = d_out["data_analysis_results"]
    state["sources"] = k_out["sources"] + w_out["sources"] + a_out["sources"] + d_out["sources"]

    v_out = verify(state)
    state.update(v_out)
    # The uploaded latency table alone says nothing about FAISS.
    assert len(state["verified_claims"]) == 3
    assert len(state["unsupported_claims"]) == 1
    assert "bench.csv" in state["unsupported_claims"][0]["claim"]
    assert state["current_route"] == "needs_more_research"

    c_out = review(state)
    assert c_out["research_iteration"] == 1
    assert c_out["critic_feedback"]["gaps"]

    rep_out = write_report(
        state,
        export_formats=["md", "pdf", "docx"],
        export_dir=tmp_path / "exports",
    )
    state.update(rep_out)
    assert state["completion_status"] == "degraded"
    assert "Degraded execution" in Path(state["report_artifacts"]["md"]).read_text("utf-8")
    assert Path(state["report_artifacts"]["md"]).is_file()
    assert Path(state["report_artifacts"]["pdf"]).is_file()
    assert Path(state["report_artifacts"]["docx"]).is_file()

    eval_scores = evaluate_research_run(state)
    assert eval_scores["grounding_score"] == 0.75
    assert eval_scores["citation_precision"] == 1.0


def test_retrieval_and_citation_evaluation_metrics() -> None:
    metrics = evaluate_retrieval_batch(
        [
            (["d1", "d2", "d3"], {"d1", "d3"}),
            (["x1", "d4", "d5"], {"d4"}),
        ],
        k=3,
    )
    assert metrics["precision_at_k"] > 0.0
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 0.75

    cited = extract_inline_citations("Claim one [src_1] and fake [missing_9].")
    assert cited == ["src_1", "missing_9"]
    validity = compute_citation_validity("Claim one [src_1] and fake [missing_9].", {"src_1"})
    assert validity["citation_precision"] == 0.5
    assert validity["dangling_citations"] == ["missing_9"]


def test_academic_provider_failure_keeps_other_results_and_warns(monkeypatch):
    def unavailable(*args, **kwargs):
        raise TimeoutError("provider details")

    monkeypatch.setattr(academic_search, "search_arxiv", unavailable)
    monkeypatch.setattr(academic_search, "search_semantic_scholar", _FakeAcademicProvider().search)
    result = specialists.search_papers(create_initial_state("Compare workflows"))
    assert result["academic_evidence"][0]["abstract"] == "Empirical study on Compare workflows."
    assert result["agent_execution_results"][0]["status"] == "degraded"
    assert "provider details" not in str(result)
