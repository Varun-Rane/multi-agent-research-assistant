"""Tests for tools (validation, export, credibility, restricted pandas) and RAG."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
import pytest

from src.rag.chunker import chunk_pages
from src.rag.loader import load_document
from src.rag.retriever import DocumentRetriever
from src.rag.vector_store import FAISSVectorStore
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
from src.tools.web_search import score_source_credibility


class _HashEmbedder:
    """Deterministic lightweight bag-of-words embedder for offline tests."""

    dim = 32

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_query(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in query.lower().split():
            vec[abs(hash(token)) % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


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


def test_rag_pipeline_pdf_chunking_faiss_and_persistence(tmp_path: Path) -> None:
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

    embedder = _HashEmbedder()
    retriever = DocumentRetriever(embedder=embedder, chunk_size=200, chunk_overlap=20)
    stats = retriever.ingest_files([pdf_path, txt_path])
    assert stats["chunks_added"] >= 2

    hits = retriever.retrieve("FAISS dense embeddings", top_k=2)
    assert len(hits) >= 1
    assert hits[0]["file_name"] in {"rag_notes.pdf", "extra.txt"}

    saved_dir = retriever.store.save(tmp_path / "faiss_idx")
    reloaded = FAISSVectorStore.load(saved_dir, embedder=embedder)
    assert reloaded.size == retriever.store.size
