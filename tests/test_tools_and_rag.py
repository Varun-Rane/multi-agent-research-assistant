"""Tests for tools (validation, export, credibility, restricted pandas) and RAG."""

from __future__ import annotations

from pathlib import Path

import httpx
import pandas as pd
import pymupdf
import pytest
from docx import Document

from src.tools import academic_search, web_search
from src.tools.academic_search import AcademicPaper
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


def test_comparison_exports_keep_units_and_citations_readable(tmp_path):
    report = (
        "- Cannot compare mean latency because of a missing unit. Mean latency was 20 ms "
        "[doc_610058f32c97464a:p1:c1] vs Mean latency was 20 [doc_3324cb8b12c2df06:p1:c1].\n"
        "- Mean latency was 20 μs. [study]\n"
        "- **[study]** Independent report"
    )
    with pymupdf.open(export_report_pdf(report, tmp_path / "units.pdf")) as pdf:
        text = pdf[0].get_text()
        assert "missing unit" in text and "20 µs" in text
        assert "[doc_610058f32c97464a:p1:c1]" in text
        assert "[study] Independent report" in text
    doc = Document(str(export_report_docx(report, tmp_path / "units.docx")))
    assert doc.paragraphs[-1].text == "[study] Independent report"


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


def test_retrieval_finds_exact_identifier_even_when_vector_scores_favor_another_page(
    tmp_path, embedder, monkeypatch
):
    path = tmp_path / "measurements.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((60, 60), "Latency measurement for AX-120 was 80 ms.")
        doc.new_page().insert_text((60, 60), "Latency measurement for AX-12 was 15 ms.")
        doc.save(path)
    retriever = DocumentRetriever(embedder)
    retriever.ingest_files([path])
    # Simulate a near-match ranked first by the vector index.
    first, second = retriever.store.chunks
    monkeypatch.setattr(
        retriever.store, "search", lambda query, *, top_k: [(first, 0.93), (second, 0.82)][:top_k]
    )
    hits = retriever.retrieve('Latency measurement for "AX-12"', top_k=1)
    assert [h["page"] for h in hits] == [2]
    assert hits[0]["score"] == 0.82
    assert hits[0]["source"]["page"] == 2
    assert not retriever.retrieve('Latency for "AX-1"', top_k=2)
    assert not retriever.retrieve('Latency for "AX-12"', min_score=0.9)
    assert retriever.retrieve("Latency for AX-12", top_k=1)[0]["page"] == 2


def test_document_reranking_uses_words_without_changing_similarity(tmp_path, embedder, monkeypatch):
    path = tmp_path / "study.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((60, 60), "Battery voltage rose after charging.")
        doc.new_page().insert_text((60, 60), "Turbine efficiency improved.")
        doc.save(path)
    retriever = DocumentRetriever(embedder)
    retriever.ingest_files([path])
    first, second = retriever.store.chunks
    monkeypatch.setattr(
        retriever.store, "search", lambda query, *, top_k: [(first, 0.84), (second, 0.81)][:top_k]
    )
    (hit,) = retriever.retrieve("Turbine efficiency", top_k=1)
    assert hit["page"] == 2 and hit["score"] == 0.81


def test_comparison_retrieves_distinct_documents_and_removes_repeated_pages(
    tmp_path, embedder, monkeypatch
):
    from src.metrics import evaluate_retrieval_batch

    path = tmp_path / "first.pdf"
    with pymupdf.open() as doc:
        for value in (15, 15, 16):
            doc.new_page().insert_text((60, 60), f"Mean latency was {value} ms.")
        doc.save(path)
    other = tmp_path / "second.txt"
    other.write_text("Mean latency was 24 ms.", encoding="utf-8")
    retriever = DocumentRetriever(embedder)
    retriever.ingest_files([path, other])
    ranked = list(zip(retriever.store.chunks, [0.95, 0.94, 0.92, 0.83], strict=True))
    monkeypatch.setattr(retriever.store, "search", lambda q, *, top_k: ranked[:top_k])
    hits = retriever.retrieve("Compare mean latency in both documents", top_k=2)
    ids = [hit["file_name"] for hit in hits]
    metrics = evaluate_retrieval_batch([(ids, {path.name, other.name})], k=2)
    assert metrics["recall_at_k"] == 1.0
    assert hits[0]["page"] == 1
    all_hits = retriever.retrieve("Mean latency", top_k=4)
    assert len(all_hits) == 3 and len({hit["text"] for hit in all_hits}) == 3


def test_web_search_reads_each_page_once_and_ranks_matching_text_first(monkeypatch):
    from contextlib import nullcontext

    import ddgs

    hits = [
        {"href": "https://example.org/report?utm_source=feed#intro", "title": "Intro"},
        {"href": "https://EXAMPLE.org/report", "title": "Same report"},
        {"href": "https://example.org/report?page=2&fbclid=abc", "title": "Results"},
        {"href": "file:///not-a-web-page"},
        {"href": "https://user:password@example.org"},
    ]

    class Search:
        def text(self, *args, **kwargs):
            return hits

    fetched = []

    def read(url, **kwargs):
        fetched.append(url)
        return "Turbine output was 42 kW." if "page=2" in url else "Company history."

    monkeypatch.setattr(ddgs, "DDGS", lambda: nullcontext(Search()))
    monkeypatch.setattr(web_search, "fetch_page_text", read)
    rows = web_search.search_duckduckgo("turbine output")
    assert fetched == ["https://example.org/report", "https://example.org/report?page=2"]
    assert [r.url for r in rows] == fetched[::-1]
    hits.reverse()
    again = web_search.search_duckduckgo("turbine output")
    assert [r.source_id for r in again] == [r.source_id for r in rows]
    hits[:] = [{"href": "https://example.org", "body": "Turbine output was 999 kW."}]
    (unread,) = web_search.search_duckduckgo("turbine output", fetch_content=False)
    assert unread.snippet and not unread.content


def test_web_extraction_finds_a_late_passage_and_ignores_navigation(monkeypatch):
    html = "<nav>Turbine output is 999 kW.</nav><article>" + "<p>General history.</p>" * 200
    html += "<p>Turbine <b>output</b> was 42 kW.</p></article>"

    def respond(request):
        return httpx.Response(200, headers={"content-type": "text/html"}, text=html)

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(web_search.httpx, "Client", lambda **kwargs: client)
    text = web_search.fetch_page_text("https://example.org", query="turbine output", max_chars=50)
    assert "Turbine output was 42 kW." in text
    assert len(text) <= 50 and "999" not in text


def test_paper_search_prefers_a_readable_copy_and_keeps_its_identity(monkeypatch):
    other = AcademicPaper(source_id="other", title="Wave power", abstract="Ocean waves.")
    missing = AcademicPaper(source_id="a", title="Turbine: Output Measurements")
    full = AcademicPaper(
        source_id="b",
        title="Turbine — output measurements",
        abstract="Turbine output was 42 kW.",
        url="https://example.org/paper",
        provider="semantic_scholar",
    )
    monkeypatch.setattr(academic_search, "search_arxiv", lambda *a, **kw: [other, missing])
    monkeypatch.setattr(academic_search, "search_semantic_scholar", lambda *a, **kw: [full])
    papers, warnings = academic_search.search_academic("turbine output")
    assert papers == [full, other] and not warnings


def test_rate_limit_keeps_arxiv_results_and_hides_request_details(monkeypatch):
    def limited(*args, **kwargs):
        request = httpx.Request("GET", "https://example.org?query=private")
        httpx.Response(429, request=request).raise_for_status()

    paper = AcademicPaper(source_id="a", title="Example study", abstract="Observed results.")
    monkeypatch.setattr(academic_search, "search_arxiv", lambda *a, **kw: [paper])
    monkeypatch.setattr(academic_search, "search_semantic_scholar", limited)
    papers, warnings = academic_search.search_academic("private")
    assert papers == [paper]
    assert "Semantic Scholar" in warnings[0] and "429" in warnings[0]
    assert "private" not in str(warnings)


def test_page_title_by_itself_cannot_become_evidence():
    html = "<html><head><title>Turbine output was 999 kW.</title></head><body></body></html>"
    assert web_search.page_passages(html, "turbine output", 100) == ""


def test_readable_web_pdf_passages_are_bounded_and_traceable(monkeypatch):
    with pymupdf.open() as doc:
        doc.new_page().insert_text(
            (40, 40), "Silver Lake Railway carried passengers to the harbour."
        )
        body = doc.tobytes()

    def respond(request):
        return httpx.Response(200, headers={"content-type": "application/pdf"}, content=body)

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(web_search.httpx, "Client", lambda **kwargs: client)
    text = web_search.fetch_page_text(
        "https://example.org/history.pdf", query="Silver Lake Railway", max_chars=100
    )
    assert text == "Silver Lake Railway carried passengers to the harbour."
    too_big = httpx.Response(200, content=b"%PDF-" + b" " * (6 * 1024 * 1024))
    assert web_search.pdf_passages(too_big, "test", 100) == ""


def test_article_ranks_absolute_topic_links_before_downloading(monkeypatch):
    from contextlib import nullcontext

    import ddgs

    class Search:
        def text(self, *args, **kwargs):
            return [
                {"href": "/redirect", "title": "Railway history"},
                {"href": "https://example.org/journal", "title": "Physics"},
                {"href": "https://example.org/blog", "title": "Railway history"},
                {"href": "https://archive.gov.in/trains.pdf", "title": "Railway history"},
            ]

    fetched = []

    def read(url, **kwargs):
        fetched.append((url, kwargs["query"]))
        return "The railway history collection is open to the public."

    monkeypatch.setattr(ddgs, "DDGS", lambda: nullcontext(Search()))
    monkeypatch.setattr(web_search, "fetch_page_text", read)
    web_search.search_duckduckgo(
        "railway history filetype:pdf", topic="Railway history", max_results=1
    )
    assert fetched == [("https://archive.gov.in/trains.pdf", "Railway history")]


@pytest.mark.parametrize("problem", ["relative", "no_results", "timeout"])
def test_article_search_retries_unusable_links_once(monkeypatch, problem):
    from contextlib import nullcontext

    import ddgs
    from ddgs.exceptions import DDGSException, TimeoutException

    calls = []

    class Search:
        def text(self, query, *, backend, max_results):
            calls.append((backend, query))
            if backend == "auto":
                if problem == "timeout":
                    raise TimeoutException("timeout")
                if problem == "no_results":
                    raise DDGSException("No results found.")
                return [{"href": "/go/v1/temporary", "title": "Museum"}]
            return [{"href": "https://example.org/museum", "title": "Museum"}]

    monkeypatch.setattr(ddgs, "DDGS", lambda: nullcontext(Search()))
    results = web_search.search_duckduckgo("Museum history", topic="Museum", fetch_content=False)
    assert [r.url for r in results] == ["https://example.org/museum"]
    assert calls == [("auto", "Museum history"), ("yahoo", "Museum history")]
