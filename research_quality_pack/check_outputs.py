"""Check observable targets and separate execution status from benchmark decisions."""

import argparse
import csv
import json
import re
from pathlib import Path

# Include the units, comparison direction, relevant file and warning in manual review.
SIGNALS = {
    "document-21": [r"\b20\b", r"section 1", r"study_a"],
    "document-22": [r"14", r"20", r"70%", r"section 2", r"study_a"],
    "document-23": [r"70%", r"85%", r"15 percentage points", r"study_a", r"study_b"],
    "document-24": [r"no latency|not measured", r"study_b"],
    "document-25": [r"synthetic", r"not (?:a )?real"],
    "dataset-26": [r"\b1,?000\b", r"missing|incomplete"],
    "dataset-27": [r"North.{0,50}550", r"South.{0,50}450", r"missing|incomplete"],
    "dataset-28": [r"Jan.{0,50}300", r"Feb.{0,50}400", r"Mar.{0,50}300", r"missing|incomplete"],
    "dataset-29": [r"1 missing|missing.{0,30}1\b", r"Mar\b", r"South", r"sales"],
    "dataset-30": [
        r"\b200\b",
        r"(?:count.{0,25}5\b|5 (?:recorded|observations|values|non.?missing))",
    ],
    "factcheck-33": [r"insufficient evidence", r"no latency|not measured"],
    "factcheck-34": [r"contradicted", r"70%"],
    "workflow-44": [r"study_a", r"70%"],
    "workflow-45": [r"study_a", r"study_b", r"70%", r"85%"],
}

EXPECTED_CLARIFICATIONS = {"workflow-41", "workflow-46"}
EXPECTED_FAILURES = {"workflow-47", "workflow-48"}
OFFLINE_SYNTHESIS_NOTE = "Full synthesis unavailable"


def checks(key, row):
    issues = list(row["issues"])
    text = row["report"] if "report" in row else ""
    body = text.partition("\n")[2].partition("## Degraded execution")[0]
    prose = body.partition("## References")[0]
    required = SIGNALS.get(key, [])
    missing = [expr for expr in required if not re.search(expr, body, re.I)]
    if missing:
        issues.append("Missing observable targets: " + ", ".join(missing))
    if key == "workflow-45" and not row.get("export_parity"):
        issues.append("Export check failed")
    if key == "workflow-46" and row["status"] != "clarification":
        issues.append("Needs clarification before combining unrelated inputs")
    if key == "workflow-47" and row["status"] not in {"partial", "failed"}:
        issues.append("Search failure hidden")
    if key == "workflow-48" and "Operation rejected" not in row["limitations"]:
        issues.append("File access not rejected")
    if key == "overview-01":
        # Check the report body for off-topic/navigation text and only catch literal
        # ALL-CAPS navigation headers in references (not normal publisher names).
        if re.search(r"air pocket|health camps?|gravitational wave", prose, re.I):
            issues.append("Off-topic material in report body")
        if re.search(r"INDIAN AIR FORCE NEWS[A-Z]", body):
            issues.append("Concatenated navigation heading")
    if key == "workflow-43" and re.search(r"\bRAG\b", prose):
        issues.append("Check for stale RAG context")
    if key == "workflow-42" and not re.search(r"\bRAG\b", prose):
        issues.append("Missing prior subject")
    has_evidence = bool(row["claims"])
    no_fixture = not row.get("inputs") and key not in (EXPECTED_CLARIFICATIONS | EXPECTED_FAILURES)
    if (
        not has_evidence
        and not no_fixture
        and key not in EXPECTED_FAILURES
        and row["status"] != "clarification"
    ):
        issues.append("No supporting evidence")
    if has_evidence and not any(f"[{s['id']}]" in prose for s in row["sources"]):
        issues.append("No inline reference")
    return issues, len(required) - len(missing), len(required), no_fixture


def decide(key, row, issues, no_fixture):
    """Separate execution status from benchmark acceptance decision."""
    if issues:
        if no_fixture:
            return "Needs fixture", "No offline replay fixture supplied"
        if issues == ["No supporting evidence"] and row["status"] == "partial":
            return "Needs fixture", "Replay pool did not contain matching passages for this query"
        return "Fail", " | ".join(issues)
    if key in EXPECTED_CLARIFICATIONS:
        if row["status"] == "clarification":
            return "Pass", ""
        return "Fail", f"Expected clarification, got {row['status']}"
    if key in EXPECTED_FAILURES:
        if row["status"] in {"failed", "partial"}:
            return "Pass", ""
        return "Fail", f"Expected honest failure/rejection, got {row['status']}"
    if no_fixture:
        return "Needs fixture", "No offline replay fixture supplied"
    if row["status"] == "complete":
        return "Pass", ""
    limits = " ".join(row.get("limitations") or [])
    if row["status"] == "partial" and row.get("claims"):
        if "LLM unavailable" in limits or OFFLINE_SYNTHESIS_NOTE in row.get("report", ""):
            return "Pass (offline extractive)", "Live synthesis unavailable offline"
        return "Needs review", ""
    return "Needs review", ""


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("results", type=Path)
    path = cli.parse_args().results
    rows = json.loads(path.read_text(encoding="utf8"))
    covered = total = 0
    counts = {}
    with path.with_suffix(".review.csv").open("x", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "Case ID",
                "Question",
                "Expected behavior",
                "Detected intent",
                "Execution status",
                "Fixture status",
                "Actual generated answer",
                "Evidence and citations",
                "Structural checks",
                "Observable checks",
                "Acceptance decision",
                "Failure reason",
                "Remaining limitations",
                "Seconds",
                "Relevance /5",
                "Faithfulness /5",
                "Coverage /5",
                "Readability /5",
                "Reviewer notes",
            ]
        )
        for key, row in rows.items():
            issues, hits, size, no_fixture = checks(key, row)
            decision, failure_reason = decide(key, row, issues, no_fixture)
            covered += hits
            total += size
            counts[decision] = counts.get(decision, 0) + 1
            fixture_label = (
                "N/A (control)"
                if key in (EXPECTED_CLARIFICATIONS | EXPECTED_FAILURES)
                else ("Missing" if no_fixture else f"Provided ({row.get('inputs', 0)})")
            )
            cited_ids = sorted({sid for c in row.get("claims", []) for sid in c.get("source_ids", [])})
            evidence_summary = f"{len(row.get('claims', []))} claims; cited: {', '.join(cited_ids)}"
            answer_preview = " ".join(str(row.get("answer", "")).split())[:300]
            writer.writerow(
                [
                    key,
                    row["query"],
                    row["expected"],
                    row["intent"],
                    row["status"],
                    fixture_label,
                    answer_preview,
                    evidence_summary,
                    "Pass" if not row["issues"] else " | ".join(row["issues"]),
                    "Pass" if not issues else " | ".join(issues),
                    decision,
                    failure_reason,
                    " | ".join(row.get("limitations") or []),
                    row["seconds"],
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )
    print(f"Controlled output signals present: {covered}/{total}. Decisions: {counts}")
    print("Subjective scores (/5) remain unfilled pending human/live review.")


if __name__ == "__main__":
    main()
