"""Sections 2-6: Document Intelligence, Academic, Data Analysis, History, and Settings."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from app.components.state_helpers import save_uploaded_bytes
from src.llm.model import LLMSettings, _is_placeholder_secret
from src.memory.checkpointer import get_sqlite_checkpointer, list_thread_history
from src.rag.retriever import DocumentRetriever
from src.tools.academic_search import CombinedAcademicSearch
from src.tools.document_tools import ALLOWED_DATA_EXTENSIONS, ALLOWED_DOCUMENT_EXTENSIONS
from src.tools.python_executor import (
    RestrictedExecutionError,
    load_tabular_dataset,
    profile_tabular_dataset,
    run_restricted_pandas_analysis,
)


def render_document_intelligence() -> None:
    """Section 2: Dedicated RAG indexing and citation-grounded document search."""
    st.header("Document Intelligence (RAG)")
    st.caption("Index PDF, TXT, and Markdown files into FAISS and inspect grounded passages.")

    exts = [e.lstrip(".") for e in sorted(ALLOWED_DOCUMENT_EXTENSIONS)]
    uploads = st.file_uploader(
        "Upload documents to index",
        type=exts,
        accept_multiple_files=True,
        key="rag_uploader",
    )

    if st.button("Build / Update FAISS Index", type="primary", disabled=not uploads):
        paths: list[Path] = []
        for f in uploads or []:
            try:
                meta = save_uploaded_bytes(f.name, f.getvalue())
                paths.append(Path(meta["file_path"]))
            except Exception as exc:
                st.error(f"Validation failed for '{f.name}': {exc}")

        if paths:
            with st.spinner("Loading embedding model & indexing chunks..."):
                retriever = DocumentRetriever()
                stats = retriever.ingest_files(paths)
            st.session_state["rag_retriever"] = retriever
            st.success(
                f"Indexed {stats['chunks_added']} chunks across "
                f"{len(stats['indexed_files'])} file(s)."
            )
            if stats["failed_files"]:
                st.warning(f"Failed files: {stats['failed_files']}")

    retriever: DocumentRetriever | None = st.session_state.get("rag_retriever")
    if retriever and retriever.store.size > 0:
        st.info(f"Active FAISS Index holds {retriever.store.size} chunk(s).")
        query = st.text_input("Query indexed documents", key="rag_query_input")
        top_k = st.slider("Top-K chunks", min_value=1, max_value=10, value=4, key="rag_top_k")
        if query:
            hits = retriever.retrieve(query, top_k=top_k)
            if not hits:
                st.warning("No matching chunks found.")
            for hit in hits:
                with st.expander(
                    f"{hit['file_name']} — Page {hit['page']} (Score: {hit['score']:.3f})"
                ):
                    st.write(hit["text"])
    else:
        st.info("Upload and index one or more documents above to start querying.")


def render_academic_research() -> None:
    """Section 3: Dedicated arXiv and Semantic Scholar literature search."""
    st.header("Academic Research")
    st.caption("Query arXiv and Semantic Scholar with preserved author, date, and link metadata.")

    col_q, col_n = st.columns([4, 1])
    query = col_q.text_input(
        "Literature search query",
        placeholder="e.g., multi-agent retrieval augmented generation verification",
        key="academic_query_input",
    )
    max_results = col_n.number_input(
        "Max per source", min_value=1, max_value=10, value=5, key="academic_max_res"
    )

    if st.button("Search Academic Literature", type="primary") and query.strip():
        with st.spinner("Querying arXiv and Semantic Scholar..."):
            client = CombinedAcademicSearch()
            papers, warnings = client.search(query, max_results=int(max_results))
        st.session_state["academic_papers_cache"] = papers
        st.session_state["academic_warnings_cache"] = warnings

    for warn in st.session_state.get("academic_warnings_cache") or []:
        st.warning(warn)

    papers = st.session_state.get("academic_papers_cache") or []
    if papers:
        st.success(f"Found {len(papers)} deduplicated paper(s).")
        for paper in papers:
            authors = ", ".join(paper.authors[:5]) or "Unknown authors"
            with st.expander(f"[{paper.provider}] {paper.title} ({paper.year or 'n.d.'})"):
                st.markdown(f"**Authors:** {authors}")
                citations = (
                    paper.citation_count if paper.citation_count is not None else "N/A"
                )
                st.markdown(
                    f"**Venue:** {paper.venue} | **Published:** {paper.published or 'N/A'} | "
                    f"**Citations:** {citations}"
                )
                if paper.url:
                    st.markdown(f"**Link:** {paper.url}")
                if paper.pdf_url:
                    st.markdown(f"**PDF:** {paper.pdf_url}")
                st.write(paper.abstract or "No abstract provided.")


def render_data_analysis() -> None:
    """Section 4: Deterministic dataset profiling and restricted Pandas runner."""
    st.header("Data Analysis")
    st.caption(
        "Analyze CSV and Excel files with Pandas/NumPy inside an AST-restricted environment."
    )

    exts = [e.lstrip(".") for e in sorted(ALLOWED_DATA_EXTENSIONS)]
    uploaded = st.file_uploader(
        "Upload a CSV or Excel dataset",
        type=exts,
        accept_multiple_files=False,
        key="data_uploader",
    )

    if uploaded is not None:
        try:
            meta = save_uploaded_bytes(uploaded.name, uploaded.getvalue())
            data_path = Path(meta["file_path"])
            profile = profile_tabular_dataset(data_path)
            df = load_tabular_dataset(data_path)
        except Exception as exc:
            st.error(f"Dataset processing error: {exc}")
            return

        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", profile["row_count"])
        c2.metric("Columns", profile["column_count"])
        c3.metric("Total Missing Cells", sum(profile["missing_values"].values()))

        st.subheader("Data Preview")
        st.dataframe(df.head(20), use_container_width=True)

        if profile["numeric_summary"]:
            st.subheader("Numeric Summary Statistics")
            st.dataframe(pd.DataFrame(profile["numeric_summary"]).T, use_container_width=True)

        if profile["top_correlations"]:
            st.subheader("Top Numeric Correlations")
            st.dataframe(profile["top_correlations"], use_container_width=True)

        st.divider()
        st.subheader("Restricted Pandas Expression Runner")
        st.caption("Assign your output to `result`. Imports and OS/file operations are blocked.")
        code = st.text_area(
            "Expression",
            value="result = df.describe().to_dict()",
            height=100,
            key="restricted_pandas_code",
        )
        if st.button("Run Restricted Analysis", type="primary"):
            try:
                out = run_restricted_pandas_analysis(df, code)
                st.write(out)
            except RestrictedExecutionError as exc:
                st.error(f"Blocked by security policy: {exc}")
            except Exception as exc:
                st.error(f"Execution failed: {exc}")


def render_research_history(active_thread_id: str) -> None:
    """Section 5: Inspect SQLite checkpoint history per thread."""
    st.header("Research History")
    st.caption("Inspect persisted LangGraph checkpoints stored in SQLite.")

    lookup_thread = st.text_input(
        "Thread ID to inspect",
        value=active_thread_id,
        key="history_thread_lookup",
    )
    if st.button("Load Thread Checkpoints", type="primary"):
        saver = get_sqlite_checkpointer()
        snapshots = list_thread_history(saver, lookup_thread)
        st.session_state["history_snapshots"] = snapshots

    snapshots = st.session_state.get("history_snapshots") or []
    if snapshots:
        st.dataframe(snapshots, use_container_width=True)
    else:
        st.info("No checkpoints loaded for this thread yet.")


def render_settings() -> None:
    """Section 6: Inspect configuration and apply session-scoped API keys."""
    st.header("Settings & Provider Diagnostics")
    st.caption(
        "Session overrides apply only to the current running process. "
        "For persistent keys, edit `.env` locally (never commit `.env`)."
    )

    settings = LLMSettings()
    c1, c2 = st.columns(2)
    c1.metric("Active LLM Provider", settings.llm_provider)
    c2.metric("Embedding Model", os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5"))

    groq_ready = not _is_placeholder_secret(settings.groq_api_key)
    hf_ready = not _is_placeholder_secret(settings.huggingfacehub_api_token)
    st.write(
        {
            "env_file_present": Path(".env").is_file(),
            "groq_api_key_configured": groq_ready,
            "huggingface_token_configured": hf_ready,
            "groq_primary_model": settings.groq_model_primary,
            "groq_fast_model": settings.groq_model_fast,
            "hf_model_id": settings.hf_model_id,
        }
    )

    st.divider()
    with st.form("session_key_form"):
        st.subheader("Session-Only Provider Override")
        provider = st.selectbox("LLM Provider", ["groq", "huggingface"])
        groq_key = st.text_input("GROQ_API_KEY (session only)", type="password")
        hf_key = st.text_input("HUGGINGFACEHUB_API_TOKEN (session only)", type="password")
        submitted = st.form_submit_button("Apply to Current Session")
        if submitted:
            os.environ["LLM_PROVIDER"] = provider
            if groq_key.strip():
                os.environ["GROQ_API_KEY"] = groq_key.strip()
            if hf_key.strip():
                os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_key.strip()
            st.success("Applied session environment settings.")
            st.rerun()
