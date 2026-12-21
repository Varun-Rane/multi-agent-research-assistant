"""Tests for tools (validation, export, credibility, restricted pandas) and RAG."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pymupdf
import pytest
from docx import Document

from src.tools.document_tools import (
    DocumentValidationError,
    export_report_docx,
    export_report_markdown,
    export_report_pdf,
    validate_uploaded_file,
)
from src.tools.python_executor import (
    RestrictedExecutionError,
    profile_tabular_dataset,
    run_restricted_pandas_analysis,
)
from src.tools.rag import DocumentRetriever, FAISSVectorStore, chunk_pages, load_document
from src.tools.web_search import score_source_credibility


def _create_sample_pdf(path: Path, text: str) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def test_file_validation_and_exports(tmp_path: Path) -> None:
    bad_ext = tmp_path / "script.exe"
    bad_ext.write_text("bad", encoding="utf-8")
    with pytest.raises(DocumentValidationError, match="Unsupported file type"):
        validate_uploaded_file(bad_ext)

    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("not a real pdf", encoding="utf-8")
    with pytest.raises(DocumentValidationError, match="%PDF-"):
        validate_uploaded_file(fake_pdf)

    report_md = "# Sample Report\n\n## Findings\n- Verified point — with dash [src1]."
    md_path = export_report_markdown(report_md, tmp_path / "out.md")
    pdf_path = export_report_pdf(report_md, tmp_path / "out.pdf")
    docx_path = export_report_docx(report_md, tmp_path / "out.docx")
    assert md_path.is_file()
    assert pdf_path.is_file() and pdf_path.stat().st_size > 0
    assert docx_path.is_file() and docx_path.stat().st_size > 0
    paragraphs = Document(str(docx_path)).paragraphs
    styles = [p.style.name for p in paragraphs if p.style]
    assert styles == ["Heading 1", "Heading 2", "List Bullet"]
    with pymupdf.open(pdf_path) as report:
        text = report[0].get_text()
        assert "Sample Report" in text and "[src1]" in text
        assert "##" not in text


def test_credibility_scoring() -> None:
    gov_score, _ = score_source_credibility("https://data.nih.gov/study", "NIH Study")
    forum_score, _ = score_source_credibility("http://quora.com/post", "")
    assert gov_score > forum_score
    assert gov_score >= 0.8


def test_restricted_pandas_executor_and_profiler(tmp_path: Path) -> None:
    csv_path = tmp_path / "metrics.csv"
    df = pd.DataFrame(
        {"model": ["A", "B", "C"], "latency_ms": [10.0, 20.0, 30.0], "acc": [0.8, 0.85, 0.9]}
    )
    df.to_csv(csv_path, index=False)

    profile = profile_tabular_dataset(csv_path)
    assert profile["row_count"] == 3
    assert profile["numeric_summary"]["latency_ms"]["mean"] == 20.0

    res = run_restricted_pandas_analysis(df, "result = float(df['latency_ms'].mean())")
    assert res == 20.0

    with pytest.raises(RestrictedExecutionError):
        run_restricted_pandas_analysis(df, "import os\nresult = os.getcwd()")

    with pytest.raises(RestrictedExecutionError):
        run_restricted_pandas_analysis(df, "result = df.__class__.__bases__")


def test_only_five_strongest_correlations_are_kept(tmp_path):
    path = tmp_path / "measurements.csv"
    df = pd.DataFrame(
        {
            "a": [1, 2, 3, 4],
            "b": [4, 3, 2, 1],
            "c": [2, 1, 4, 3],
            "d": [1, 4, 2, 3],
            "constant": [1, 1, 1, 1],
        }
    )
    df.to_csv(path, index=False)
    pairs = profile_tabular_dataset(path)["top_correlations"]
    assert len(pairs) == 5
    assert pairs[0] == {"col_a": "a", "col_b": "b", "pearson_r": -1.0}
    assert all("constant" not in pair.values() for pair in pairs)
    scores = [abs(pair["pearson_r"]) for pair in pairs]
    assert scores == sorted(scores, reverse=True)


def test_dataset_profile_keeps_statistics_without_copying_text_values(tmp_path: Path) -> None:
    path = tmp_path / "survey.csv"
    path.write_text("name,score\nparticipant-one,10\nparticipant-two,20\n", encoding="utf-8")

    profile = profile_tabular_dataset(path)

    assert profile["columns"] == ["name", "score"]
    assert profile["numeric_summary"]["score"]["mean"] == 15.0
    assert "participant-" not in str(profile)


@pytest.mark.parametrize(
    "code",
    [
        "result = df.to_csv('out.csv')",
        "result = df['x'].to_pickle('out.pkl')",
        "result = df.describe().to_json('out.json')",
        "result = pd.read_csv('in.csv')",
        "result = np.load('data.npy')",
        "result = np.save('data.npy', df)",
        "result = df.query('x > 1')",
        "result = df.agg('to_csv')",
        "result = df.apply(pd.read_csv)",
        "result = df.to_csv",
        "result = df._mgr",
        "result = getattr(df, 'to_csv')('out.csv')",
        "writer = df.to_csv\nresult = writer('out.csv')",
        "result = df.describe().to_dict(into=pd.DataFrame)",
        "result = df['x'] = 1",
        "while True: break",
        "result = df" + ".head()" * 50,
    ],
)
def test_executor_rejects_unapproved_operations(code, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RestrictedExecutionError):
        run_restricted_pandas_analysis(pd.DataFrame({"x": [1, 2]}), code)
    assert not list(tmp_path.iterdir())


def test_executor_supports_read_only_analysis():
    df = pd.DataFrame({"x": [1, 2, 3]})
    for expression, expected in (
        ("df.describe().to_dict()", df.describe().to_dict()),
        ("np.mean(df['x'])", 2),
        ("df[['x']].head(2).to_dict()", {"x": {0: 1, 1: 2}}),
        ("len(df)", 3),
    ):
        assert run_restricted_pandas_analysis(df, f"result = {expression}") == expected


def test_rag_pipeline_pdf_chunking_faiss_and_persistence(tmp_path: Path, embedder) -> None:
    pdf_path = _create_sample_pdf(
        tmp_path / "rag_notes.pdf",
        "LangGraph uses typed StateGraph nodes and FAISS stores dense embeddings.",
    )
    txt_path = tmp_path / "extra.txt"
    txt_path.write_text("Groq provides fast inference for open-weight models.", encoding="utf-8")

    pages = load_document(pdf_path)
    assert len(pages) == 1
    assert pages[0].metadata["page"] == 1

    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=20)
    assert chunks[0].metadata["file_name"] == "rag_notes.pdf"

    retriever = DocumentRetriever(embedder=embedder, chunk_size=200, chunk_overlap=20)
    stats = retriever.ingest_files([pdf_path, txt_path])
    assert stats["chunks_added"] >= 2

    hits = retriever.retrieve("FAISS dense embeddings", top_k=2)
    assert len(hits) >= 1
    assert hits[0]["file_name"] in {"rag_notes.pdf", "extra.txt"}

    saved_dir = retriever.store.save(tmp_path / "faiss_idx")
    reloaded = FAISSVectorStore.load(saved_dir, embedder=embedder)
    assert reloaded.size == retriever.store.size
