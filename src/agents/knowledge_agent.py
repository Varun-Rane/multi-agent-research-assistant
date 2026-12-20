"""Agent 4: Knowledge Base / RAG Agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.graph.state import ResearchState
from src.llm.model import invoke_agent_llm
from src.rag.retriever import DocumentRetriever
from src.tools.document_tools import ALLOWED_DOCUMENT_EXTENSIONS


def _extract_document_paths(uploaded_documents: list[dict[str, Any]]) -> list[Path]:
    paths: list[Path] = []
    for item in uploaded_documents:
        raw_path = str(item.get("file_path") or "").strip()
        if not raw_path:
            continue
        p = Path(raw_path)
        if p.suffix.lower() in ALLOWED_DOCUMENT_EXTENSIONS and p.is_file():
            paths.append(p)
    return paths


def _task_query_for(state: ResearchState) -> str:
    for task in state.get("research_plan") or []:
        if task.get("agent") == "knowledge" and task.get("description"):
            return str(task["description"])
    return state.get("user_query", "")


def run(
    state: ResearchState,
    *,
    retriever: DocumentRetriever | None = None,
    llm: Any = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Retrieve grounded evidence from uploaded PDF/TXT/MD documents."""
    doc_paths = _extract_document_paths(state.get("uploaded_documents") or [])
    if not doc_paths and (retriever is None or retriever.store.size == 0):
        return {
            "rag_evidence": [],
            "agent_execution_results": [
                {
                    "agent": "knowledge",
                    "status": "skipped",
                    "reason": "No valid uploaded documents available.",
                }
            ],
        }

    active_retriever = retriever or DocumentRetriever()
    ingest_stats: dict[str, Any] = {"indexed_files": [], "failed_files": []}
    if doc_paths and active_retriever.store.size == 0:
        ingest_stats = active_retriever.ingest_files(doc_paths)

    query = _task_query_for(state)
    chunks = active_retriever.retrieve(query, top_k=top_k)

    if not chunks:
        return {
            "rag_evidence": [],
            "agent_execution_results": [
                {
                    "agent": "knowledge",
                    "status": "failed" if ingest_stats.get("failed_files") else "completed",
                    "reason": "Document indexing failed."
                    if ingest_stats.get("failed_files")
                    else "No matching passages.",
                    "chunks_retrieved": 0,
                    "failed_files": ingest_stats.get("failed_files", []),
                }
            ],
        }

    context_blocks = [
        f"[{c['source_id']}] ({c['file_name']}, p. {c['page']}): {c['text']}" for c in chunks
    ]
    grounded_summary, event = invoke_agent_llm(
        "knowledge",
        "Question: {query}\n\nRetrieved Context:\n{context}",
        {"query": query, "context": "\n\n".join(context_blocks)},
        tier="fast",
        temperature=0.0,
        fallback="Kept the document excerpts without synthesis.",
        llm=llm,
    )
    if ingest_stats.get("failed_files"):
        event["status"] = "degraded"
        event["reason"] = (event.get("reason", "") + " Some documents failed to index.").strip()

    evidence_items: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        evidence_items.append(
            {
                "source_id": chunk["source_id"],
                "agent": "knowledge",
                "file_name": chunk["file_name"],
                "page": chunk["page"],
                "score": chunk["score"],
                "summary": grounded_summary if (idx == 0 and grounded_summary) else chunk["text"],
                "excerpt": chunk["text"],
            }
        )
        sources.append(chunk["source"])

    return {
        "rag_evidence": evidence_items,
        "sources": sources,
        "agent_execution_results": [
            {
                **event,
                "chunks_retrieved": len(chunks),
                "indexed_files": ingest_stats.get("indexed_files", []),
                "failed_files": ingest_stats.get("failed_files", []),
            }
        ],
    }
