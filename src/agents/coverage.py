"""Track the request independently of how many individual claims passed review."""

import re
from pathlib import Path

from src.agents.response import TOPICS, missing_coverage
from src.tools.paper_sections import paper_passages


def objective_status(state, facts, review_gap=""):
    brief = state.get("structured_query", {})
    criteria = brief.get("criteria", [])
    operations = brief.get("operations", [])
    sources = {s["source_id"]: s for s in state.get("sources", [])}
    documents = brief.get("documents", [])
    profiles = state.get("data_analysis_results", [])
    rows = []
    missing = missing_coverage(brief, facts)
    originals = brief.get("requirements",[]) if criteria or operations else []
    for name in dict.fromkeys([*brief.get("objectives", []),*originals]):
        tasks = [
            t for t in state.get("research_plan", []) if name in t.get("expected_evidence", [name])
        ]
        reason = ""
        action = "retrieve"
        pending = False
        matches = facts
        if name in criteria:
            matches = [f for f in facts if paper_passages(f["claim"], name)]
            found = {
                str(Path(sources[sid]["file_path"]))
                for f in matches
                for sid in f["source_ids"]
                if sources[sid].get("file_path")
            }
            absent = [Path(path).name for path in documents if path not in found]
            if absent:
                reason = "No supported passage in " + ", ".join(absent)
        elif criteria and name not in {"page citations","comparison table","similarities","differences"}:
            reason="Criterion requires a more specific document search."
            action="clarify"
            matches=[]
        elif criteria:
            pending = True
            action = "synthesize"
            if name == "page citations":
                if any(not sources[s].get("page") for f in facts for s in f["source_ids"]):
                    reason = "Missing page information."
            elif len(documents) < 2 or not any(row["status"] == "supported" for row in rows):
                reason = "No shared criterion with evidence in both papers."
                action = "retrieve"
        elif operations:
            action = "clarify"
            matches = []
            for profile in profiles:
                outputs = profile.get("operations", {})
                keys = list(profile.get("charts", {})) if name == "visualization" else [name]
                relevant = [
                    f
                    for f in facts
                    if profile["source_id"] in f["source_ids"]
                    and any(outputs.get(key) == f["claim"] for key in keys)
                ]
                if not relevant or len(relevant) < len(keys):
                    reason = (
                        profile.get("operation_issues", {}).get(name)
                        or "Check the column, aggregation or time order."
                    )
                matches.extend(relevant)
            pending = name == "visualization"
        elif name in TOPICS:
            matches = [f for f in facts if re.search(TOPICS[name], f["claim"], re.I)]
        if not matches or name in missing:
            reason = reason or "No supporting evidence."
        if review_gap and re.search(rf"\b{re.escape(name)}\b", review_gap, re.I):
            # Treat a negative review conservatively, but don't demote explicitly supported items.
            negative = re.split(
                r"\b(?:but|however|they do not|lacks?|without)\b",
                review_gap,
                flags=re.I,
            )
            if len(negative) == 1 or re.search(
                rf"\b{re.escape(name)}\b", " ".join(negative[1:]), re.I
            ):
                reason = reason or "Verifier requested more evidence."
        ids = list(dict.fromkeys(sid for f in matches for sid in f["source_ids"]))
        rows.append(
            dict(
                id=name.casefold().replace(" ", "-"),
                description=name,
                required=True,
                task_ids=[t["task_id"] for t in tasks if "task_id" in t],
                agents=list(dict.fromkeys(t.get("agent") for t in tasks)),
                evidence_ids=ids,
                status="missing" if reason else "pending" if pending else "supported",
                missing=reason,
                action=action if reason or pending else "",
            )
        )
    return rows
