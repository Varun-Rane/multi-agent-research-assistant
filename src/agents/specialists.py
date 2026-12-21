"""Four independent nodes. Each returns original evidence and the sources it came from."""

import os
from pathlib import Path

from src.state import ResearchState
from src.tools.academic_search import search_academic
from src.tools.document_tools import ALLOWED_DATA_EXTENSIONS, ALLOWED_DOCUMENT_EXTENSIONS
from src.tools.python_executor import profile_tabular_dataset
from src.tools.web_search import search_duckduckgo


def running_task(state: ResearchState, agent: str) -> dict:
    """The supervisor runs at most one task per specialist in each batch."""
    for task in state.get("research_plan", []):
        if task.get("agent") == agent and task.get("status") == "running":
            return task
    return {}


def task_query(state: ResearchState, agent: str) -> str:
    return running_task(state, agent).get("description") or state["user_query"]


def uploaded_paths(state: ResearchState, extensions: frozenset[str]) -> list[Path]:
    paths = []
    for upload in state.get("uploaded_documents", []):
        path = Path(upload.get("file_path") or "")
        if path.suffix.lower() in extensions and path.is_file():
            paths.append(path)
    return paths


def search_documents(state: ResearchState, *, retriever=None, top_k=5) -> dict:
    paths = uploaded_paths(state, ALLOWED_DOCUMENT_EXTENSIONS)
    if not paths and (retriever is None or not retriever.store.size):
        return {
            "rag_evidence": [],
            "agent_execution_results": [
                {"agent": "knowledge", "status": "skipped", "reason": "No documents attached."}
            ],
        }

    if retriever is None:
        # Import FAISS only when a document actually needs indexing.
        from src.tools.rag import DocumentRetriever

        retriever = DocumentRetriever()
    event = {"agent": "knowledge", "status": "completed"}
    if paths and not retriever.store.size:
        event.update(retriever.ingest_files(paths))

    chunks = retriever.retrieve(task_query(state, "knowledge"), top_k=top_k)
    event["chunks_retrieved"] = len(chunks)
    if event.get("failed_files"):
        event.update(status="degraded" if chunks else "failed", reason="Document indexing failed.")
    elif not chunks:
        event["reason"] = "No matching passages."

    evidence = []
    for hit in chunks:
        evidence.append(
            {
                "agent": "knowledge",
                "source_id": hit["source_id"],
                "file_name": hit["file_name"],
                "page": hit["page"],
                "score": hit["score"],
                "excerpt": hit["text"],
            }
        )
    return {
        "rag_evidence": evidence,
        "sources": [hit["source"] for hit in chunks],
        "agent_execution_results": [event],
    }


def search_web(state: ResearchState, *, min_credibility=0.35) -> dict:
    query = task_query(state, "web")
    results = search_duckduckgo(query, max_results=int(os.getenv("WEB_SEARCH_MAX_RESULTS", "5")))
    evidence = []
    sources = []
    for result in results:
        if result.credibility_score < min_credibility:
            continue
        source = result.model_dump(exclude={"content", "snippet", "credibility_reasons"})
        sources.append({**source, "type": "web"})
        # Keep display metadata in sources. Evidence only needs the passage and its identity.
        evidence.append(
            {
                "agent": "web",
                "source_id": result.source_id,
                "url": result.url,
                "content": result.content or result.snippet,
            }
        )

    return {
        "web_evidence": evidence,
        "sources": sources,
        "agent_execution_results": [
            {
                "agent": "web",
                "status": "completed",
                "results_found": len(results),
                "results_kept": len(evidence),
            }
        ],
    }


def search_papers(state: ResearchState) -> dict:
    query = task_query(state, "academic")
    papers, warnings = search_academic(
        query, max_results=int(os.getenv("ACADEMIC_MAX_RESULTS", "5"))
    )
    event = {
        "agent": "academic",
        "status": "completed",
        "papers_found": len(papers),
        "warnings": warnings,
    }
    if warnings:
        event.update(
            status="degraded" if papers else "failed",
            reason="Academic search was incomplete. " + " ".join(warnings),
        )
    elif not papers:
        event["reason"] = "No papers found."

    sources = []
    evidence = []
    for paper in papers:
        source = paper.model_dump(exclude={"abstract", "pdf_url", "citation_count", "provider"})
        sources.append({**source, "type": "academic"})
        evidence.append(
            {
                "agent": "academic",
                "source_id": paper.source_id,
                "url": paper.url,
                "year": paper.year,
                "abstract": paper.abstract,
            }
        )
    return {"academic_evidence": evidence, "sources": sources, "agent_execution_results": [event]}


def analyze_data(state: ResearchState) -> dict:
    # A refinement keeps the same files. A new question clears previous profiles.
    if state.get("data_analysis_results") and any(
        e.get("agent") == "data_analysis" and e.get("status") == "completed"
        for e in state.get("agent_execution_results", [])
    ):
        return {
            "agent_execution_results": [
                {
                    "agent": "data_analysis",
                    "status": "completed",
                    "reason": "Reused the dataset statistics from this question.",
                }
            ]
        }
    paths = uploaded_paths(state, ALLOWED_DATA_EXTENSIONS)
    profiles = []
    sources = []
    failures = []
    for index, path in enumerate(paths, start=1):
        try:
            profile = profile_tabular_dataset(path)
        except Exception as exc:
            failures.append({"file": path.name, "error": type(exc).__name__})
            continue
        source_id = f"data_{index}_{path.stem}"
        profile.update(source_id=source_id, agent="data_analysis")
        profiles.append(profile)
        sources.append(
            {
                "source_id": source_id,
                "title": f"Dataset: {path.name}",
                "file_path": str(path),
                "type": "dataset",
            }
        )

    event = {
        "agent": "data_analysis",
        "status": "completed",
        "datasets_analyzed": len(profiles),
        "failures": failures,
    }
    result = {
        "data_analysis_results": profiles,
        "sources": sources,
        "agent_execution_results": [event],
    }
    if not paths:
        event.update(status="skipped", reason="No CSV or Excel files attached.")
    elif failures:
        event.update(
            status="degraded" if profiles else "failed", reason="Some datasets could not be read."
        )
        if not profiles:
            result["errors"] = [
                {"agent": "data_analysis", "error_type": "DatasetError", "message": str(failure)}
                for failure in failures
            ]
    return result
