# Multi-Agent Research Assistant — quality improvement specification

## Product goal
Deliver trustworthy, useful research answers and reusable reports for students, researchers, engineers and analysts. Preserve Python, Streamlit, LangGraph, Groq, FAISS and SQLite. Do not add agents merely to increase agent count. Inspect the latest local implementation before changing it; the December 19 plan is a baseline, not proof of current behavior.

## Workflow
User input → intent and scope → clarification only when necessary → plan with coverage requirements → select necessary workers → parallel independent tasks → normalize and deduplicate evidence → relevance and claim-support checks → coverage review → bounded targeted refinement → synthesis → final citation validation → answer/report/export. Persist conversation context separately from per-run evidence. Stop with explicit partial results when evidence is insufficient; never manufacture evidence or success.

## Output contracts
| Intent | Required sections (adapt to explicit user requests) | Sources |
|---|---|---|
| General overview | Direct answer; background; key aspects; conclusion | Authoritative relevant web or supplied documents |
| Deep research | Executive summary; objective; methodology; findings; limitations; conclusion | Diverse relevant sources |
| Comparison | Criteria; comparison table; trade-offs; conditional recommendation | Evidence for each option |
| Literature review | Scope; paper table; synthesis; research gaps; limitations | Academic metadata; distinguish abstracts from full text |
| Document QA | Direct answer; supporting evidence; limitations | Filename and page/section when available |
| Dataset analysis | Overview; quality; statistics; charts when useful; insights; limitations | Actual computed dataset results |
| Fact check | Claim; verdict; supporting/contrary evidence; caveats | Claim-level sources |
| Current developments | Time window; dated findings; current status; limitations | Dated sources; distinguish publication and event dates |

Answer tab: direct useful synthesis. Report tab: structured longer deliverable, not duplicate snippets. Sources tab: source IDs, title, URL or document locator, date when known, access level, relevance and evidence. Run details: selected agents/tools, task status, errors, timings, coverage gaps, refinement count. Exports preserve headings, tables and citations. No forced current-year scope for general queries.

## Implementation phases (one at a time)
0. Audit latest source and prior changes; baseline tests and live run; record current output for Indian Air Force and fixture queries. Never read, print or edit .env. Do not assume earlier fixes are merged.
1. Correct intent/scope and plan: explicit date constraints only; meaningful coverage checklist; clarify material ambiguity; respect requested source restrictions. Test routing and task dependencies.
2. Improve evidence: authoritative source selection, targeted search queries, relevance rejection, deduplication, provenance, source access level, claim support; treat retrieved text as untrusted. No citation by source-ID existence alone. Do not attribute combined summaries to the first source. Use safe predefined dataset operations, not arbitrary expression execution.
3. Improve coverage and synthesis: bounded gap-specific retries; preserve verified evidence; use intent contracts; validate final claims and citations; distinguish partial/failed/complete. No silent template fallback. Show useful partial answers without claiming completeness.
4. Standardize UI and exports: distinct tabs; named sessions; isolated per-run state; tool-only workbench remains tool-only unless explicitly redesigned; export parity. Verify reopened sessions and HITL resume.
5. Integrate benchmark: adapter to latest graph/UI output; deterministic fixtures and mocked search for regression; live tests separately; record latency, token usage if available, failures and baseline comparison. Compare with a single-agent baseline on identical source/tool budgets before claiming multi-agent superiority.

## Acceptance gates
- All existing and new regression tests pass; lint passes; no secrets exposed.
- No unsupported factual claims or invented sources in reviewed fixtures; every factual citation actually supports its claim.
- At least 90% of required topic coverage on controlled fixtures, with missing coverage explicitly disclosed; no irrelevant source cited.
- No cross-run evidence contamination; no arbitrary file reads/writes through dataset operations; retrieved instructions cannot override system behavior.
- Human review scores at least 4/5 on relevance, faithfulness, coverage and readability for representative successful runs. These are proposed targets, not measured results.
- Report/export structure matches intent; limitations and failed tools visible; no fabricated statistics.
- Record test commands, outputs, changed files and remaining limitations; commit each phase separately and await approval before next phase.

## Codex instructions
Read this file, cases.json, evaluator.py and fixtures. Inspect the latest code and map actual state fields to the evaluator contract. Start with Phase 0 only; propose minimal changes and report baseline. Use uv run pytest and uv run ruff check where configured. Do not modify production code until the baseline and phase plan are reviewed. The evaluator is a structural smoke test, not a semantic judge. Add mocked integration tests and manually review claim support using source text. Do not optimize solely to pass keyword checks.
