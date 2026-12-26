"""Sections 2-6: Document Intelligence, Academic, Data Analysis, History, and Settings."""

from __future__ import annotations

import os
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from app.results import _export_menu, _sources, reader_citations, trend_chart
from src.llm import LLMSettings, _is_placeholder_secret
from src.memory import (
    delete_chats,
    delete_report,
    get_sqlite_checkpointer,
    list_reports,
    list_thread_history,
    open_report,
    rename_chat,
)
from src.tools.academic_search import search_academic
from src.tools.document_tools import (
    ALLOWED_DATA_EXTENSIONS,
    ALLOWED_DOCUMENT_EXTENSIONS,
    save_uploaded_bytes,
)
from src.tools.python_executor import (
    RestrictedExecutionError,
    load_tabular_dataset,
    profile_dataframe,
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
                st.error(f"Validation failed for '{f.name}' ({type(exc).__name__})")

        if paths:
            with st.spinner("Indexing documents…"):
                from src.tools.rag import DocumentRetriever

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
            papers, warnings = search_academic(query, max_results=int(max_results))
        st.session_state["academic_papers_cache"] = papers
        st.session_state["academic_warnings_cache"] = warnings

    for warn in st.session_state.get("academic_warnings_cache") or []:
        st.warning(warn)

    papers = st.session_state.get("academic_papers_cache") or []
    if papers:
        st.success(f"Found {len(papers)} deduplicated paper(s).")
        match = st.text_input("Filter papers by title, author, venue or year").casefold()
        papers = [
            p for p in papers if match in f"{p.title} {p.authors} {p.venue} {p.year}".casefold()
        ]
        if len(papers) > 1:
            st.dataframe(
                [
                    {
                        "Title": p.title,
                        "Year": p.year,
                        "Venue": p.venue,
                        "Citations": p.citation_count,
                    }
                    for p in papers
                ],
                hide_index=True,
                alt="Comparison of paper metadata",
            )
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


def show_dataset(df, profile):
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", profile["row_count"])
    c2.metric("Columns", profile["column_count"])
    c3.metric("Missing cells", sum(profile["missing_values"].values()))

    st.caption(f"Exact duplicate rows · {profile.get('duplicates', 0)}")
    trend_chart(profile)
    st.subheader("First 20 rows")
    st.dataframe(df.head(20), alt="First 20 rows of the uploaded dataset")

    if profile["numeric_summary"]:
        st.subheader("Summary statistics")
        st.dataframe(
            pd.DataFrame(profile["numeric_summary"]).T,
            alt="Descriptive statistics by numeric column",
        )

        column = st.selectbox("Distribution", list(profile["numeric_summary"]))
        values = df[column].dropna()
        if not values.empty:
            bins = pd.cut(values, bins=min(12, values.nunique())).value_counts(sort=False)
            bins.index = bins.index.astype(str)
            st.bar_chart(bins, sort=False, alt=f"Distribution of recorded values for {column}")
    if profile["top_correlations"]:
        st.subheader("Strongest correlations")
        st.dataframe(profile["top_correlations"], alt="Strongest numeric correlations")


@st.cache_data(scope="session", max_entries=1, show_spinner="Reading dataset…")
def read_dataset(name: str, data: bytes):
    path = save_uploaded_bytes(name, data)["file_path"]
    df = load_tabular_dataset(path)
    return df, profile_dataframe(df, Path(path))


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
            df, profile = read_dataset(uploaded.name, uploaded.getvalue())
        except Exception as exc:
            st.error(f"Dataset processing error ({type(exc).__name__})")
            return

        show_dataset(df, profile)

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
                st.error(f"Calculation failed ({type(exc).__name__})")


def saved_reports(chats):
    st.caption(
        "Each completed report with evidence is a separate version. Open a version to export it."
    )
    saver = get_sqlite_checkpointer()
    with closing(saver.conn):
        reports = list_reports(saver, chats)
        search = st.text_input("Search reports", icon=":material/search:").strip().casefold()
        names = {chat["thread_id"]: chat["title"] for chat in chats}
        versions = {
            key: f"{datetime.fromisoformat(created).astimezone():%d %b %Y · %H:%M:%S} · {question}"
            for key, thread, question, created in reports
            if search in f"{question} {names.get(thread, '')}".casefold()
        }
        if not versions:
            st.info("No saved reports match this view.")
            return
        version = st.selectbox("Report version", list(versions), format_func=versions.get)
        state = open_report(saver, version)
        if not state:
            st.warning("This report is no longer available.")
            return
        owner_thread = next((t for k, t, _, _ in reports if k == version), None)
        with st.container(horizontal=True):
            _export_menu(state["final_answer"])
            if owner_thread and st.button(
                "Open chat", icon=":material/forum:", key=f"open_report_chat_{version}"
            ):
                st.session_state.open_chat_id = owner_thread
                st.rerun()
            with st.popover("Delete version", icon=":material/delete:"):
                st.write("Remove this version from Saved reports? The original chat will remain.")
                if st.button("Remove from library", key=f"remove_{version}"):
                    delete_report(saver, version)
                    st.rerun()
        st.markdown(reader_citations(state["final_answer"]))
        _sources(state)


def confirm_deletion(ids):
    label = "Delete all chats" if len(ids) > 1 else "Delete chat"
    st.caption(
        "This permanently deletes the selected conversations and their report versions. "
        "Files already saved on disk are retained."
    )
    key = "_".join(ids)
    confirmed = st.checkbox("I understand this cannot be undone", key="confirm_" + key)
    if st.button(label, key="delete_" + key, disabled=not confirmed) and confirmed:
        saver = get_sqlite_checkpointer()
        with closing(saver.conn):
            delete_chats(saver, ids)
        st.session_state.reset_active = st.session_state.get("thread_id") in ids
        st.session_state.pop("titles", None)
        st.rerun()


def render_research_history() -> None:
    """Browse saved conversations and reopen the selected thread."""
    st.title("Research history", anchor=False)
    chats = st.session_state.get("chats", [])
    if not chats:
        st.info("Ask a question in Assistant to start your first chat.")
        return
    view = st.segmented_control(
        "View",
        ["Chats", "Saved reports"],
        default="Chats",
        selection_mode="single",
        key="library_view",
    )
    if view == "Saved reports":
        saved_reports(chats)
        return
    query = (
        st.text_input(
            "Search chats",
            placeholder="Search by title or latest question",
            icon=":material/search:",
        )
        .strip()
        .casefold()
    )
    matches = [
        c
        for c in chats
        if query in c["title"].casefold() or query in c.get("question", "").casefold()
    ]
    if not matches:
        st.caption("No chats match your search.")
    today = datetime.now().astimezone().date()
    groups: dict[str, list[dict]] = {}
    for chat in matches:
        day = datetime.fromisoformat(chat["updated"]).astimezone().date()
        if day == today:
            bucket = "Today"
        elif day == today - timedelta(days=1):
            bucket = "Yesterday"
        elif day >= today - timedelta(days=7):
            bucket = "Last 7 days"
        else:
            bucket = "Older"
        groups.setdefault(bucket, []).append(chat)
    for bucket, bucket_chats in groups.items():
        st.subheader(bucket, anchor=False)
        for chat in bucket_chats:
            thread = chat["thread_id"]
            timestamp = datetime.fromisoformat(chat["updated"]).astimezone()
            with st.container(border=True, gap="xsmall"):
                if st.button(
                    chat["title"][:160],
                    key=f"open_{thread}",
                    icon=":material/forum:",
                    type="tertiary",
                ):
                    st.session_state.open_chat_id = thread
                    st.rerun()
                status = chat["status"].replace("_", " ").capitalize()
                st.caption(f"{timestamp:%d %b %Y · %H:%M}  ·  {status}")
                with st.expander("Manage chat", key=f"manage_{thread}", on_change="rerun") as panel:
                    if panel.open:
                        title = st.text_input(
                            "Chat name", chat["title"][:120], max_chars=120, key=f"title_{thread}"
                        )
                        if st.button("Rename", key=f"rename_{thread}", disabled=not title.strip()):
                            saver = get_sqlite_checkpointer()
                            with closing(saver.conn):
                                rename_chat(saver, thread, title)
                            st.rerun()
                        confirm_deletion([thread])
                with st.expander(
                    "Research steps", key=f"steps_{thread}", on_change="rerun"
                ) as steps:
                    if steps.open:
                        saver = get_sqlite_checkpointer()
                        with closing(saver.conn):
                            snapshots = list_thread_history(saver, thread)
                        st.dataframe(snapshots, alt="Recent research steps in the selected chat")

    if len(chats) > 1:
        with st.expander("Delete all chats", on_change="rerun") as danger:
            if danger.open:
                confirm_deletion([c["thread_id"] for c in chats])


def render_settings() -> None:
    """Show the model configuration for this server."""
    st.title("Settings", anchor=False)
    st.caption(
        "Changes apply to this browser session. Leave a key blank to keep its current value."
    )
    settings = st.session_state.get("model_settings") or LLMSettings()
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
            st.session_state.model_settings = LLMSettings(
                LLM_PROVIDER=provider,
                GROQ_API_KEY=groq_key.strip() or settings.groq_api_key,
                HUGGINGFACEHUB_API_TOKEN=hf_key.strip() or settings.huggingfacehub_api_token,
            )
            st.rerun()
