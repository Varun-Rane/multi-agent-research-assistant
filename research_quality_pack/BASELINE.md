# Research Desk quality audit • 23 December 2026

## Starting point

The working tree contained the verification recheck and uncommitted application changes. No old results were replaced. The original 13 tests had two passes, five partial results and six failures. The subsequent five-case recheck recovered source passages but did not demonstrate complete answers.

The fresh pre-change run passed 230 tests in 67.71 s and all three evaluator unit tests. Ruff passed for app, src and tests. The offline 48-case run recorded 25 structural passes, 46 partial statuses, two failures and median graph latency of 0.067 s. Seventeen runs had at least one accepted finding. Nineteen had no replay input, including failure and safety controls. A structural pass can be an honest failure.

## Reproduction

Run from the repository root with the existing uv environment. Choose a fresh results filename. The harness refuses to overwrite prior runs.

```powershell
uv run --frozen --offline pytest
uv run --frozen --offline ruff check app src tests
uv run --frozen --offline python -m unittest discover -s research_quality_pack
uv run --frozen --offline python research_quality_pack/run_offline.py data/exports/quality-v2/repeat.json --cache .pytest_cache/eval13
uv run --frozen --offline python research_quality_pack/evaluator.py data/exports/quality-v2/repeat.json
```

The cache is local and optional. Without it public searches return no hits. The harness replays previously collected public passages on topic and uses the pack's synthetic files, a deterministic lexical embedder and temporary SQLite. No model or external service is needed. It exercises selection from a fixed pool, not live search quality. Latency excludes provider calls and model loading. The old graph exposes its report as the only persisted response. The adapter uses that when an independent answer is absent. The original evaluator checks IDs, intent and status only.

## Root causes and phase gates

| Phase | Implementation scope | Check before moving on |
| --- | --- | --- |
| 0 | Offline pack adapter and baseline | Record real outputs and failures before editing production |
| 1 | src/agents/planning.py, critic.py, workflow.py, state.py | Route ordinary topics away from unnecessary academic search, distinguish local files, avoid invented years, preserve dependency scheduling |
| 2 | specialists.py, verification.py, tools/rag.py, dataset_queries.py, python_executor.py | Select the correct study and section, ground percentages and sales totals, reject irrelevant or instruction-only text |
| 3 | report.py, articles.py, prompts.py, critic.py | Review prose, check claim references and missing scope, provide useful partial responses without passing excerpts off as synthesis |
| 4 | app/main.py, assistant.py, results.py, views.py, src/memory.py, tools/document_tools.py | Reopen named threads and report versions, show distinct views and charts, test deletion on disposable data only |
| 5 | src/llm.py, workflow.py, tools/rag.py, app/views.py | Bound retries, keep diagnostics safe, avoid cross-session provider changes and repeated embedding work |
| 6 | Pack, tests, README | Rerun all 48 cases, review real examples against their evidence, record unmet human and live gates |

## Inspection notes

- The old fallback sent overview questions to both public agents. The Indian Air Force replay started with a historical excerpt and included academic noise. No blanket current-year restriction was observed on this query.
- Document retrieval already balanced files. The loss occurred downstream when keyword matching discarded section text and failed to identify which study the question named. All five document cases had zero findings.
- The sales total request instead listed a mean of 200 and unrelated descriptive values. The CSV contains five recorded values totalling 1000 and one missing observation. The workbench already limits expressions to an AST interpreter.
- The report prioritizer orders excerpts. Coverage was not checked against the requested sections. Historical fallback HTTP statuses alone cannot determine the underlying cause of a 400 error.
- SQLite already stores turns and original sources. Chat titles were derived from the latest question. Rename, deletion and a saved version library were absent. The settings form modified process-wide credentials.
- Keep the existing run reset, citation source checks, method retrieval, independent agents and human clarification resume behavior. No new orchestration framework or agent is required.

