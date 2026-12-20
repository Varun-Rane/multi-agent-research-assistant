"""Sections 2-6: Document Intelligence, Academic, Data Analysis, History, and Settings."""

from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path

import pandas as pd
import streamlit as st

from app.components.state_helpers import save_uploaded_bytes
from src.llm.model import LLMSettings, _is_placeholder_secret
from src.memory.checkpointer import get_sqlite_checkpointer, list_thread_history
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
    st.title("Search documents", anchor=False)
    st.caption("Find passages in your PDFs, text files and Markdown notes.")

    exts = [e.lstrip(".") for e in sorted(ALLOWED_DOCUMENT_EXTENSIONS)]
    uploads = st.file_uploader(
        "Upload documents to index",
        type=exts,
        accept_multiple_files=True,
        key="rag_uploader",
    )

    if st.button("Index documents", icon=":material/library_add:", disabled=not uploads):
        paths: list[Path] = []
        for f in uploads or []:
            try:
                meta = save_uploaded_bytes(f.name, f.getvalue())
                paths.append(Path(meta["file_path"]))
            except Exception as exc:
                st.error(f"Validation failed for '{f.name}': {exc}")

        if paths:
            with st.spinner("Indexing documents…"):
                from src.rag.retriever import DocumentRetriever

                retriever = DocumentRetriever()
                stats = retriever.ingest_files(paths)
            st.session_state["rag_retriever"] = retriever
            st.success(
                f"Indexed {stats['chunks_added']} chunks across "
                f"{len(stats['indexed_files'])} file(s)."
            )
            if stats["failed_files"]:
                st.warning(f"Failed files: {stats['failed_files']}")

    retriever = st.session_state.get("rag_retriever")
    if retriever and retriever.store.size > 0:
        st.caption(f"{retriever.store.size} passages indexed")
        query = st.text_input("Query indexed documents", key="rag_query_input")
        top_k = st.slider("Passages to show", min_value=1, max_value=10, value=4, key="rag_top_k")
        if query:
            hits = retriever.retrieve(query, top_k=top_k)
            if not hits:
                st.warning("No matching chunks found.")
            for hit in hits:
                with st.expander(
                    f"{hit['file_name']} — Page {hit['page']} (Score: {hit['score']:.3f})"
                ):
                    st.write(hit["text"])


def render_academic_research() -> None:
    """Section 3: Dedicated arXiv and Semantic Scholar literature search."""
    st.title("Find papers", anchor=False)
    st.caption("Search arXiv and Semantic Scholar by topic or keyword.")

    col_q, col_n = st.columns([4, 1])
    query = col_q.text_input(
        "Research topic",
        placeholder="How do research agents verify citations?",
        key="academic_query_input",
    )
    max_results = col_n.number_input(
        "Max per source", min_value=1, max_value=10, value=5, key="academic_max_res"
    )

    if st.button("Search papers", icon=":material/search:") and query.strip():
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
                citations = paper.citation_count if paper.citation_count is not None else "N/A"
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
    st.title("Data analysis", anchor=False)
    st.caption("Explore your dataset, check for missing values and calculate statistics.")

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
        c3.metric("Missing cells", sum(profile["missing_values"].values()))

        st.subheader("First 20 rows")
        st.dataframe(df.head(20), alt="First 20 rows of the uploaded dataset")

        if profile["numeric_summary"]:
            st.subheader("Summary statistics")
            st.dataframe(
                pd.DataFrame(profile["numeric_summary"]).T,
                alt="Descriptive statistics by numeric column",
            )

        if profile["top_correlations"]:
            st.subheader("Strongest correlations")
            st.dataframe(profile["top_correlations"], alt="Strongest numeric correlations")

        st.divider()
        st.subheader("Custom calculation")
        st.caption(
            "Assign one expression to `result`. Try `result = df['price'].mean()` "
            "with your column name. Only selected in-memory operations are available."
        )
        code = st.text_area(
            "Expression",
            value="result = df.describe().to_dict()",
            height=100,
            key="restricted_pandas_code",
        )
        if st.button("Run calculation", icon=":material/play_arrow:"):
            try:
                out = run_restricted_pandas_analysis(df, code)
                st.write(out)
            except RestrictedExecutionError as exc:
                st.error(f"Blocked by security policy: {exc}")
            except Exception as exc:
                st.error(f"Execution failed: {exc}")


def render_research_history() -> None:
    """Section 5: Inspect SQLite checkpoint history per thread."""
    st.title("Research history", anchor=False)
    st.caption("Look up saved questions and research steps by thread ID.")

    lookup_thread = st.text_input(
        "Thread ID",
        value=st.session_state["thread_id"],
        key="history_thread_lookup",
    )
    if st.button("Load history", icon=":material/history:"):
        saver = get_sqlite_checkpointer()
        with closing(saver.conn):
            st.session_state["history_snapshots"] = list_thread_history(saver, lookup_thread)

    snapshots = st.session_state.get("history_snapshots") or []
    if snapshots:
        st.dataframe(snapshots, alt="Saved queries and workflow status for the selected thread")
    elif "history_snapshots" in st.session_state:
        st.info("No saved runs for this thread.")


def render_settings() -> None:
    """Section 6: Inspect configuration and apply session-scoped API keys."""
    st.title("Settings", anchor=False)
    st.caption(
        "These settings affect the running server. Save persistent keys in your local `.env`."
    )
    settings = LLMSettings()
    st.subheader("Model connections", anchor=False)
    for label, token, model in (
        ("Groq", settings.groq_api_key, settings.groq_model_primary),
        ("Hugging Face", settings.huggingfacehub_api_token, settings.hf_model_id),
    ):
        with st.container(horizontal=True, vertical_alignment="center"):
            ready = not _is_placeholder_secret(token)
            st.markdown(f"**{label}**")
            st.badge("Key configured" if ready else "No key", color="green" if ready else "gray")
            st.caption(model)
    with st.expander("Model details"):
        st.text(f"Fast model  ·  {settings.groq_model_fast}")
        st.text(f"Embeddings  ·  {os.getenv('EMBEDDING_MODEL_NAME', 'BAAI/bge-small-en-v1.5')}")
        st.caption("Local .env found" if Path(".env").is_file() else "No local .env found")

    with st.form("session_key_form", clear_on_submit=True):
        st.subheader("Provider settings", anchor=False)
        providers = ["groq", "huggingface"]
        provider = st.selectbox(
            "Preferred provider", providers, index=int(settings.llm_provider == "huggingface")
        )
        groq_key = st.text_input("Groq API key", type="password")
        hf_key = st.text_input("Hugging Face token", type="password")
        submitted = st.form_submit_button("Apply settings", icon=":material/check:")
        if submitted:
            os.environ["LLM_PROVIDER"] = provider
            if groq_key.strip():
                os.environ["GROQ_API_KEY"] = groq_key.strip()
            if hf_key.strip():
                os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_key.strip()
            st.rerun()
