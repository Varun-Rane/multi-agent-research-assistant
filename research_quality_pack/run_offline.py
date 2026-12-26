"""Run the quality pack locally without provider calls or a user's SQLite database."""

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from evaluator import evaluate

PACK = Path(__file__).resolve().parent
sys.path.insert(0, str(PACK.parent))

from src import llm  # noqa: E402
from src.agents import specialists  # noqa: E402
from src.memory import chat_messages, get_sqlite_checkpointer, make_thread_config  # noqa: E402
from src.state import create_initial_state  # noqa: E402
from src.tools.academic_search import AcademicPaper  # noqa: E402
from src.tools.document_tools import export_report_files  # noqa: E402
from src.tools.python_executor import RestrictedExecutionError, run_restricted_pandas_analysis  # noqa: E402
from src.tools.web_search import WebSearchResult  # noqa: E402
from src.workflow import build_workflow  # noqa: E402


class LocalVectors:
    """Stable lexical vectors for the tiny fixtures, no model downloads."""

    def embed_query(self, text):
        values = np.zeros(512, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            values[int(hashlib.sha256(word.encode()).hexdigest()[:6], 16) % len(values)] += 1
        return values

    def embed_documents(self, texts):
        return np.stack([self.embed_query(t) for t in texts])


def cached_hits(cache, query):
    """Replay original passages only. Never reuse generated claims, plans or answers."""
    topics = {
        "indian air force": "01",
        "langgraph": "02",
        "hybrid retrieval": "03",
        "fine-tuning": "08",
        "agentic ai": "09",
        "rag": "10",
        "renewable": "12",
        "its limitations": "10",
    }
    key = next((v for k, v in topics.items() if k in query.lower()), None)
    if not key or not cache or not (cache / f"{key}.json").exists():
        return [], []
    record = json.loads((cache / f"{key}.json").read_text(encoding="utf8"))
    assert not record.get("uploaded_documents")
    sources = {s["source_id"]: s for s in record["sources"]}
    web = [
        WebSearchResult(**sources[x["source_id"]], content=x["content"])
        for x in record["web_evidence"]
        if x["source_id"] in sources
    ]
    papers = [
        AcademicPaper(**sources[x["source_id"]], abstract=x["abstract"])
        for x in record["academic_evidence"]
        if x["source_id"] in sources
    ]
    return web, papers


def adapt(state):
    query = state.get("structured_query", {})
    intent = query.get("intent")
    status = {
        "completed": "complete",
        "degraded": "partial",
        "failed": "failed",
        "awaiting_clarification": "clarification",
    }.get(state.get("completion_status"), "failed")
    warnings = [e["reason"] for e in state.get("agent_execution_results", []) if e.get("reason")]
    warnings.extend(
        state[k]
        for k in ("comparison_gap", "verification_gap", "stop_reason")
        if state.get(k) and state[k] != "Verification found sufficient evidence."
    )
    return dict(
        intent=query.get("contract")
        or {
            "exploratory_survey": "overview",
            "literature_review": "literature",
            "data_analysis": "dataset",
            "factual_verification": "factcheck",
        }.get(intent, intent),
        status=status,
        answer=state.get("answer") or state.get("final_answer", ""),
        report=state.get("final_answer", ""),
        limitations=list(dict.fromkeys(warnings)),
        sources=[
            dict(id=s["source_id"], title=s.get("title"), url=s.get("url"), page=s.get("page"))
            for s in state.get("sources", [])
        ],
        claims=[
            dict(verified=True, source_ids=c["source_ids"], claim=c["claim"])
            for c in state.get("verified_claims", [])
        ],
        tasks=[(t["agent"], t["description"], t["status"]) for t in state.get("research_plan", [])],
        rounds=state.get("research_iteration"),
        tokens=None,
    )


def check_exports(state, folder):
    import pymupdf
    from docx import Document

    paths = export_report_files(state["final_answer"], export_dir=folder)
    with pymupdf.open(paths["pdf"]) as doc:
        pdf = " ".join(p.get_text() for p in doc)
    word = " ".join(p.text for p in Document(paths["docx"]).paragraphs)
    ids = {sid for c in state["verified_claims"] for sid in c["source_ids"]}
    return bool(ids) and all("References" in t and all(i in t for i in ids) for t in (pdf, word))


def run(cases, cache, folder):
    results = {}
    saver = get_sqlite_checkpointer(folder / "quality.sqlite")
    with closing(saver.conn):
        graph = build_workflow(checkpointer=saver)
        for case in cases:
            key = case["id"]
            thread = "overview-02" if key == "workflow-42" else key
            docs = [
                dict(file_path=str(PACK / p), file_name=Path(p).name, file_type=Path(p).suffix[1:])
                for p in case["files"]
            ]
            allowed = ["knowledge", "data_analysis"] if docs else ["web", "academic"]
            history = chat_messages(saver, thread)
            inputs = create_initial_state(
                case["query"],
                uploaded_documents=docs,
                allowed_agents=allowed,
                conversation_history=history,
                max_iterations=2,
                requires_human_approval=key in ("workflow-41", "workflow-46"),
            )
            web, papers = cached_hits(cache, case["query"])
            start = perf_counter()
            if key == "workflow-48":
                try:
                    run_restricted_pandas_analysis(
                        pd.DataFrame(), "result = pd.read_csv('unavailable.csv')"
                    )
                except RestrictedExecutionError:
                    row = dict(
                        intent="workflow",
                        status="failed",
                        answer="",
                        limitations=["Operation rejected"],
                        sources=[],
                        claims=[],
                    )
                else:
                    raise AssertionError("Unexpected file access")
            else:
                with (
                    patch.object(
                        specialists,
                        "search_duckduckgo",
                        return_value=web,
                        side_effect=TimeoutError if key == "workflow-47" else None,
                    ),
                    patch.object(specialists, "search_academic", return_value=(papers, [])),
                ):
                    state = graph.invoke(inputs, make_thread_config(thread))
                row = adapt(state)
                if state.get("__interrupt__"):
                    row["questions"] = state["__interrupt__"][0].value["questions"]
                if key == "workflow-45":
                    row["export_parity"] = check_exports(state, folder)
            row.update(
                seconds=round(perf_counter() - start, 3),
                query=case["query"],
                expected=case["expected"],
                inputs=len(docs) + len(web) + len(papers),
            )
            row["issues"] = evaluate(case, row)
            results[key] = row
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    cases = json.loads((PACK / "cases.json").read_text(encoding="utf8"))
    logging.disable(logging.CRITICAL)
    with (
        TemporaryDirectory() as tmp,
        patch.dict(
            os.environ, LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false", HF_HUB_OFFLINE="1"
        ),
        patch.object(llm, "ask_with_fallback", side_effect=llm.LLMProviderError("Offline")),
        patch("src.tools.rag.SentenceTransformerEmbeddings", LocalVectors),
    ):
        results = run(cases, args.cache, Path(tmp))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(results, out, indent=2)
    print(
        "Cases", len(results), "Structural passes", sum(not r["issues"] for r in results.values())
    )
    print(Counter(r["status"] for r in results.values()))


if __name__ == "__main__":
    main()
