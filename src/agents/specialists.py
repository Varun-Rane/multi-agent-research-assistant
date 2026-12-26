"""Four independent nodes. Each returns original evidence and the sources it came from."""

import os
from pathlib import Path

from src.agents.planning import document_question
from src.agents.verification import has_article_passage
from src.state import ResearchState
from src.tools.academic_search import search_academic
from src.tools.dataset_queries import (
    DatasetQuestionError,
    analyze_operations,
    dataset_label,
    dataset_profiles,
    dataset_request,
)
from src.tools.document_tools import (
    ALLOWED_DATA_EXTENSIONS,
    ALLOWED_DOCUMENT_EXTENSIONS,
    asks_for_methods,
    document_comparison,
)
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

    event = {"agent": "knowledge", "status": "completed"}
    if retriever is None:
        from src.tools.rag import document_index

        retriever, info = document_index(paths)
        event.update(info)
    elif paths and not retriever.store.size:
        event.update(retriever.ingest_files(paths))

    query = task_query(state, "knowledge")
    question = document_question(state)
    if query == state["user_query"]:
        query = question
    elif document_comparison(question) and not document_comparison(query):
        query = f"Compare documents for {query}"
    if document_comparison(question) and asks_for_methods(question):
        top_k = max(top_k, 3 * len(paths))
    criteria = state.get("structured_query", {}).get("criteria")
    if criteria:
        task = running_task(state, "knowledge")
        wanted = task.get("expected_evidence", criteria)
        searches = [c for c in criteria if c in wanted]
        event["searches"] = searches
        selected = {}
        for criterion in searches:
            prompt = criterion.removeprefix("variant ") + " proposed approach"
            count = 2
            if task.get("round"):
                prompt = criterion.removeprefix("variant ") + " experimental details and discussion"
                count = 4
            for hit in retriever.retrieve(
                prompt, top_k=count * max(1, len(paths)), criterion=criterion
            ):
                selected[hit["source_id"]] = hit
        chunks = list(selected.values())
    else:
        chunks = retriever.retrieve(query, top_k=top_k)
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
    limit = int(os.getenv("WEB_SEARCH_MAX_RESULTS", "5"))
    request = state.get("structured_query", {})
    timeline = request.get("timeline", False)
    if topic := request.get("article_topic"):
        results = search_duckduckgo(
            query,
            max_results=limit,
            timeout_seconds=10,
            max_content_chars=4500,
            topic=topic,
        )
    else:
        results = search_duckduckgo(query, max_results=limit)
    evidence = []
    sources = []
    unreadable = 0
    for result in sorted(results, key=lambda r: r.credibility_score, reverse=True):
        if result.credibility_score < min_credibility:
            continue
        if not result.content.strip():
            unreadable += 1
        if topic and not has_article_passage(topic, result.content, timeline=timeline):
            continue
        source = result.model_dump(exclude={"content", "snippet", "credibility_reasons"})
        sources.append(
            {
                **source,
                "type": "web",
                "access": "page text" if result.content.strip() else "metadata only",
            }
        )
        if not result.content.strip():
            continue
        evidence.append(
            {
                "agent": "web",
                "source_id": result.source_id,
                "url": result.url,
                "content": result.content,
            }
        )

    event = {
        "agent": "web",
        "status": "completed",
        "results_found": len(results),
        "results_kept": len(evidence),
    }
    attempts = getattr(results, "attempts", [])
    if attempts:
        event["search_attempts"] = attempts
        event["search_summary"] = " · ".join(
            f"{a['provider']} ({a['query']}) — "
            + (
                a.get("error")
                or f"{a['raw']} results, {a['accepted']} valid, "
                f"{a['read']} read, {a['usable']} matched"
            )
            + (" (page rate limit)" if a.get("page_rate_limited") else "")
            for a in attempts
        )
    if not results and attempts:
        event.update(
            status="degraded", reason="Search returned no usable links. " + event["search_summary"]
        )
    elif not results:
        event.update(
            status="degraded",
            reason="Search provider returned no matching links.",
        )
    elif unreadable and not evidence:
        event.update(
            status="degraded",
            reason=(
                f"Found {len(results)} link(s), but none produced readable page text "
                "(access blocked, timeout, or JS-only page). Search snippets were excluded."
            ),
        )
    elif unreadable:
        event.update(
            status="degraded",
            reason=(
                f"Read {len(evidence)} of {len(results)} page(s). "
                "Some pages could not be read; search snippets were excluded from evidence."
            ),
        )
    elif timeline and not evidence:
        event["reason"] = "No dated event about the requested subject was found."
    return {"web_evidence": evidence, "sources": sources, "agent_execution_results": [event]}


def search_papers(state: ResearchState) -> dict:
    query = task_query(state, "academic")
    papers, warnings = search_academic(
        query, max_results=int(os.getenv("ACADEMIC_MAX_RESULTS", "5"))
    )
    request = state.get("structured_query", {})
    timeline = request.get("timeline", False)
    if topic := request.get("article_topic"):
        papers = [
            paper
            for paper in papers
            if has_article_passage(topic, paper.abstract, timeline=timeline)
        ]
    if any(not paper.abstract.strip() for paper in papers):
        warnings = [*warnings, "Papers without abstracts were excluded from evidence."]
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
        sources.append(
            {
                **source,
                "type": "academic",
                "access": "abstract" if paper.abstract.strip() else "metadata only",
            }
        )
        if not paper.abstract.strip():
            continue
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
    issues = []
    _, kind, selector = dataset_request(state["user_query"], state.get("conversation_history", []))
    for index, path in enumerate(paths, start=1):
        try:
            operations = state.get("structured_query", {}).get("operations")
            if operations:
                tables = [analyze_operations(path, state["user_query"], operations)]
            else:
                tables = dataset_profiles(path, kind, selector)
        except DatasetQuestionError as exc:
            issues.append(f"{path.name} — {exc}")
            continue
        except Exception as exc:
            failures.append({"file": path.name, "error": type(exc).__name__})
            continue
        for number, profile in enumerate(tables, start=1):
            source_id = f"data_{index}_{path.stem}"
            if kind == "group" and not operations:
                source_id += f"_g{number}"
            profile.update(source_id=source_id, agent="data_analysis")
            profiles.append(profile)
            sources.append(
                {
                    "source_id": source_id,
                    "title": f"Dataset: {dataset_label(profile)}",
                    "file_path": str(path),
                    "type": "dataset",
                    "access": "computed",
                }
            )

    event = {
        "agent": "data_analysis",
        "status": "completed",
        "datasets_analyzed": len(paths) - len(failures) - len(issues),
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
    if issues:
        event["question_issue"] = " ".join(issues)
        event["reason"] = (event.get("reason", "") + " " + event["question_issue"]).strip()
        if not failures:
            event["status"] = "degraded"
    return result
