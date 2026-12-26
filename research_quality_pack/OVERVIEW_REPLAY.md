# Overview failure review · 26 December 2026

## Handover

The local tree at the start of the review had 26 modified tracked files and 18 untracked files over commit `09bd31c`. Nothing was staged. Git only records the combined edits. It cannot identify the author of each uncommitted line.

The Streamlit assistant starts or resumes a LangGraph thread using SQLite. A fresh question resets run evidence. Query understanding determines scope, clarification and permitted workers. The planner and supervisor schedule document, web, academic and dataset tasks. The evidence collector joins worker results. Verification checks statements against registered sources. A bounded critic can request more work. The report agent renders cited prose or labeled evidence. Standalone workbenches run separately.

The local changes include intent contracts, document and spreadsheet handling, named chats and report versions, Groq JSON mode, bounded provider handling, read limits, better web extraction, balanced verifier input and paragraph review. These were preserved. The earlier five-case recheck recorded evidence recovery. The 48-case MVP review recorded 9 passes, 19 extractive passes and 20 cases needing fixtures. All nine earlier live scenarios were degraded. The four-case retest had 10, 7, 10 and 0 verified claims for the overview, document, frameworks and hybrid retrieval respectively. Those results do not establish live readiness.

The ignored `.pytest_cache/eval13` scripts perform initial checks, retries, re-verification, synthesis replays, five-case review and scorecard generation. They were inspected and left alone. The supplied quality pack and all historical results were preserved.

## Failed run

The second saved public-topic run ended on 25 December at 13:29:37 UTC. SQLite was opened read-only. Counts below come from saved nodes and offline reconstruction with the original filters and input limits. Raw provider responses and request IDs were not persisted.

| Checkpoint steps | Operation | Observed result |
| --- | --- | --- |
| 0–2 | Input, reset and understanding | Overview, no date restriction, no clarification, web only |
| 3–4 | Plan and dispatch | Indian Air Force official overview |
| 5–6 | Search and collect | 7 results, 4 reads, 39.96 s in the worker |
| 7 | Verification | No decisions retained, placeholder, coverage gap |
| 8–9 | Critic and dispatch | Indian Air Force history overview |
| 10–11 | Search and collect | Another 7 results, 5 reads, 36.33 s in the worker |
| 12 | Verification | Empty assessment path, model reason about missing claims |
| 13 | Critic | Declined more research. Two critic visits produced one extra search |
| 14 | Report | No supported claims, no draft attempted, degraded |

| Cumulative input | Initial | After refinement |
| --- | ---: | ---: |
| Unique registered sources | 7 | 13 |
| Successful page reads | 4 | 9 |
| Unique sources with text | 4 | 8 |
| Extracted statement fragments | 99 | 318 |
| Sentence shape and length screen | 59 | 110 |
| Distinct eligible source passages after relevance filtering | 14 | 22 |
| Sources contributing relevant passages | 3 | 5 |
| Local candidate findings | 9 | 15 |
| Numbered passages sent to the verifier | 9 | 15 |
| Original verified claims | 0 | 0 |
| New verbatim matches with an empty model review | 7 | 13 |

The sentence screen checks terminal punctuation and 5–90 words. It is a mechanical count. Relevance uses the existing topic, statement, noise and source checks. The verifier takes up to three passages per source in round-robin order, capped at 40. The two post-fix rows were replayed independently from the actual saved inputs. A fresh run may stop after the first search.

## Failure and repair

In `src/agents/verification.py`, `_collect_passages` generated candidate statements. `assess_passages` sent the user text and numbered original passages, while `VERIFICATION_SYSTEM` asked for an audit of candidate claims. The request omitted the objectives and left the relationship between passages and claims implicit. The phrase “No specific claims were provided for verification.” came through the model's `sufficiency_reason`. No application branch requires user-provided claims.

The schema accepts an empty or omitted claims list. The old `verify` used local candidates only for `assessment is None`. A parsed object with an empty list instead hit `if not assessment.claims` and inserted a synthetic unsupported placeholder. That bypassed the available matches. Replaying empty parsed responses reproduced both stored claim lists, verification gaps and routes. The original provider JSON cannot be recovered from the checkpoints, so an omitted field and an explicit empty array cannot be distinguished.

The fix names the candidate statements and objectives, records the model decision count, and treats empty reviews separately from explicit rejection. Overview fallback uses verbatim objective matches with original source and age checks, labels them as excerpts, and skips prose generation. The existing verified-claims channel carries these extractive matches for citation rendering. The diagnostics distinguish them from model decisions. Missing organizational objectives drive individual searches. Reviewed paragraphs survive an omitted objective, which can be filled with labeled supporting text. Literal negation reversals and invented numbers are excluded before the semantic review.

## Verification and limits

The public regression fixture contains three short passages with their original IDs and URLs. Run `uv run --offline --frozen pytest tests/test_overview_replay.py` for the targeted regression. The replay covers empty, rejecting and selective reviewers, objective-specific searches, paraphrase retention and false statements. The full suite ran sequentially with provider credentials disabled and settings-file loading disabled. All 304 tests passed. Two pytest plugin import warnings concerned assertion rewriting. Ruff lint and formatting passed. A temporary local Streamlit session reopened the fixture result and displayed Answer, Report, Sources and Run details without server warnings.

The two live budget ledgers record 26 and 12 requests. The earlier README also counts two JSON-mode calls outside the first ledger, bringing the reported scripted usage to 40. The manual four HTTP successes align with verification, critic, verification, critic. These are inferred from node order and timing. There is no authoritative total for other manual requests or remaining allowance. This investigation made zero provider calls.

Live drafting, search variability and factual accuracy across topics remain unconfirmed. The next check is a fresh manual question in the actual application. Reopening a historical result displays its saved output.

