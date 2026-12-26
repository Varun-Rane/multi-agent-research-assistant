# Research Desk

**Autonomous multi-source research and evidence verification assistant**

Ask one question across documents, data, web pages and paper abstracts. The Assistant
plans research tasks, checks the findings against their sources and writes a cited report.

## Which screen should I use?

| I want to… | Open | What I get |
| --- | --- | --- |
| Investigate a question across sources | **Assistant** | Findings with citations, limitations and an exportable report |
| Find where a document says something | **Documents** | Matching passages with file names, page numbers and similarity scores |
| Discover relevant studies | **Papers** | A combined list of arXiv and Semantic Scholar results with abstracts and links when available |
| Explore a spreadsheet | **Data analysis** | A table preview, missing values, statistics, correlations and restricted Pandas calculations |

**All chats** lets you search by latest question or thread ID, reopen a conversation
and inspect its research steps. **Settings** controls the model provider and keys. Attach files directly in **Assistant** when you want them in a
report. Its document search is separate from the index on the Documents screen.

The Assistant has four presets. **All sources** lets the planner choose from files,
data, web pages and papers. **Files only** limits it to attachments. **Web & papers**
excludes attachments. **Quick overview** allows all sources with a smaller default
budget for follow-up research.

## Run it

Use Python 3.11 or 3.12 and uv. Run these commands from the project root.

```powershell
uv sync --locked
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
uv run streamlit run app/main.py
```

Open the local URL printed by Streamlit. The project defaults to a single-user
workspace at `127.0.0.1`. Everyone with access to that server shares the same chat
history, files and provider configuration. Keep it local. Restart Streamlit after
changing server or theme settings. Use the top-right menu to select light or dark
appearance.

For model responses, set `GROQ_API_KEY` in your local `.env`. A Hugging Face token
(`HUGGINGFACEHUB_API_TOKEN`) enables the alternate provider. Keep both keys private.
The project uses `openai/gpt-oss-120b` and `openai/gpt-oss-20b` through Groq by
default. If Groq reports an unavailable model, check `GROQ_MODEL_PRIMARY` and
`GROQ_MODEL_FAST` in your local `.env` against the models available to your account.
Restart Streamlit after changing these values.
With no keys, the app uses rules and marks the run as limited. Web and paper searches
still need internet access. Document search downloads BGE-small on first use.

## Continue a saved chat

Select a conversation in **Recent chats**, or open **All chats** for the full list grouped
chronologically (**Today**, **Yesterday**, **Last 7 days**, **Older**). You can search,
rename or delete individual chats (or delete all chats after explicit confirmation).
Deleting a chat removes its private checkpoints and report entries while keeping files
already saved on disk.

Switch to **Saved reports** inside **All chats** to browse completed report versions,
search by question or chat title, download Markdown/PDF/Word exports, jump back to the
original conversation with **Open chat**, or remove an individual version without
deleting the chat.

The latest answer, research mode, saved attachments and any pending clarification
return when you open the chat without rerunning research or calling the LLM. Expand
**Earlier questions** to read prior reports. Use **Attach** to remove a previous file
or replace a missing one. A follow-up keeps recent conversation context and checks fresh
evidence for the new question. **New chat** starts a separate thread.

## Write a cited article

1. In **Assistant**, select **Web & papers** and keep two extra research rounds in **Options**.
2. Ask “Prepare a detailed blog report on the topic of Indian Air Force”.
3. **Report** opens first. Use **Answer** to read the supporting passages and **Sources**
   to distinguish cited material from other search results. **Run details** shows
   the search queries, provider failures and evidence gaps.
4. If you open an older failed run, use **Retry** to repeat the search with the new logic.

For a short timeline, try “Generate a brief report on Indian Air Force from its
history, milestones to the current”. The assistant separates the subject from the
requested time range. It looks for earlier milestones and a development dated in
the current calendar year. A forecast or an undated page alone cannot establish
current status. The report flags a missing period. A dated event only supports
what happened at that time. A year in a study description or publication date
does not establish a milestone. The timeline keeps reviewed entries in chronological
order and quotes the original evidence for any year where the draft fails review.

If an article search returns no usable links, the app tries the Yahoo backend in
DDGS once. It can also try different search terms within the research budget.
The reader supports web pages and text PDFs up to 6 MiB and 12 pages. Search
snippets are excluded. The model drafts
the article from numbered findings and reviews each paragraph against the cited
passages. Review can miss errors. Check the original sources before publishing.

For other articles, unsupported paragraphs are omitted. If writing or review fails, or fewer than two
reviewed paragraphs remain, the report shows labelled source excerpts. If no passages
match, the app explains the gap and disables export. You can attach a relevant PDF
or text document and try the same request in **Files only**.

## Try a benchmark comparison

Attach a CSV, XLSX or XLS file in **All sources** and select **Compare benchmarks**.
Edit the prompt to name the model, dataset, metric columns, units and evaluation
conditions. For example, ask “Compare mean accuracy and latency in my uploaded
benchmark dataset with published results for the same model. Cite both sources
and flag conflicting findings.”

Check **Sources** for the supporting data and papers. The assistant flags missing
evidence on either side. Inspect experimental conditions yourself before interpreting
a difference. Citation checks alone cannot establish that two studies are comparable.

## Try a local example

Save this text as `latency.csv`. The mean latency in the sample dataset is 20.0.

```csv
latency
10
20
30
```

1. In **Assistant**, choose **Files only** and attach `latency.csv`.
2. Ask **What is the mean latency?** Pandas calculates the answer from the CSV.
3. To try two types of evidence, start a new question with both the CSV and this
   README attached. Ask the same question. Compare the sentence above with the
   independently calculated statistic under **Sources**. The README is a demo
   statement about the same data, so it adds no independent measurements.
4. Open **Run details** to see the plan, agent activity and unsupported claims.
   Use **Export** to download Markdown, PDF or Word.

The source setting controls which specialists run. If you configure a hosted LLM,
the app can send the question and relevant evidence to that provider even in
**Files only** mode. Use data you are allowed to share.

## Find the right document passage

Use **Documents** for a passage search, or ask a question in **Assistant** with
the file attached. Put a phrase in double quotes when it must match exactly.
For example, a search for `"AX-12"` excludes `AX-120`. The retriever also recognizes
a single identifier such as `AX-12` and questions such as “What was the mean
latency for model Alpha?” The answer checks the named target in the matching
sentence. It can also use a short heading such as `Model Alpha` immediately above a
measurement on the same page. For a follow-up like “What about the maximum?”,
it uses the earlier question to identify the model and reads the current attachments.

The retriever combines FAISS similarity with query word overlap when sorting
passages. The score displayed in **Documents** is the original cosine similarity.
Repeated passages from the same file appear once. Comparisons prioritize a result
from each matching file. Inspect the cited file and page to check the context.

### Compare two documents

1. Create two small text files with these example sentences.

   | File | Example text |
   | --- | --- |
   | `first.txt` | Both tests used eight workers. Mean latency was 15 ms. |
   | `second.txt` | Both tests used eight workers. Mean latency was 24 ms. |

2. Attach both in **Files only** and ask “Where do the uploaded documents agree or disagree?”
3. Check for one shared finding with both citations and a conflict between 15 ms and
   24 ms. Ask “Compare latency in both documents” to focus on that measurement.
4. Remove one file and repeat. The report should explain that a comparison needs
   evidence from two different documents. Two pages of one document count as one file.

### Check the units

Replace the two files with the following sample sentences and ask “Compare latency
in both documents.” Keep the first file fixed and change the second for each check.

| First file | Second file | Expected answer |
| --- | --- | --- |
| Mean latency was 20 ms. | Mean latency was 0.02 s. | Same value with both original units and citations |
| Mean latency was 20 ms. | Mean latency was 0.025 s. | Conflicting measurements |
| Mean latency was 20 ms. | Mean latency was 20. | Both readings shown, missing unit, comparison unresolved |
| Mean latency was 20 ms. | Median latency was 25 ms. | Different statistics, no direct comparison |

In **Files only**, simple comparisons use the original measurements from matching
document passages. A verified quote can still lack the unit needed for comparison.
Open **Sources** to inspect the two passages. **Retry** recomputes a saved result
with the current code and the attachments still available in that chat.

For a spreadsheet, a name like `latency_ms` identifies the unit of the computed
mean. In **All sources**, ask “Compare mean latency in my uploaded benchmark
dataset with published results.” A paper still needs a relevant measurement.
Check hardware, workload and sample size before interpreting differences.

## Check web and paper evidence

Use **Web & papers** for public questions. The web search removes common tracking
parameters and reads each distinct result URL once per search. It ranks passages
by query words when a page is long. It reads up to about one million characters
per page, so very long or dynamically rendered pages may have missing text.

**Papers** combines arXiv and Semantic Scholar results. When titles differ only
in spacing, case or common punctuation, the app prefers a record with an abstract
and keeps that record’s own citation. Title matching can merge different papers
with the same name. Check authors and dates before drawing conclusions.

The Assistant lists links to unreadable pages and papers without abstracts under
**Sources**. Only readable passages or abstracts can support findings from these
searches. If a provider rate limits a request, check **Run details** for the warning
and review the remaining sources.

## Ask about individual groups

Save this as `trials.csv` and attach it in **Assistant**. Choose **Files only**.

```csv
model,latency
Alpha,10
Alpha,20
Beta,60
```

| Ask | Expected answer |
| --- | --- |
| What is the mean latency? | 30 across the whole file |
| What is the mean latency for model Alpha? | 15 from 2 of 3 rows |
| What about the maximum? | 20 for Alpha |
| Mean latency where model = Beta | 60 for Beta |
| Compare mean latency by model | Alpha 15 and Beta 60, each with a citation |
| Mean latency for model Gamma | A message that no rows match |

The [dataset tool](src/tools/dataset_queries.py) selects rows before computing
statistics. You can use one exact, case-insensitive filter or group by one column.
If a value occurs in multiple columns, name the column explicitly. Grouping is
limited to 20 groups per file to keep the report manageable. Missing numeric
cells are excluded from means. Sample standard deviation needs two values.

The assistant can calculate a scoped statistic locally without a model. A request
to compare your data with published research still uses the research workflow.
Inspect the selection and row count in **Answer** and **Report** before comparing
results. The row filter syntax does not support ranges or combined conditions.

## Read the code in this order

1. Open [src/state.py](src/state.py). `ResearchState` is the shared dictionary.
   Each node returns the keys it changes. A reducer tells LangGraph how to combine
   answers that arrive in parallel.
2. Open [src/workflow.py](src/workflow.py) and start at `build_workflow`.
   `add_node` registers a function. `add_edge` connects two steps.
   `add_conditional_edges` uses a function to choose the next step.
3. Follow the ten roles below. Five can call a language model (understanding,
   planning, verification, review and reporting). The supervisor uses Python rules
   to select specialists. The four specialists can run in parallel and use tools
   to collect passages, abstracts and calculated values.
4. Open [app/assistant.py](app/assistant.py) to see the graph run from a chat message.
   [app/main.py](app/main.py) handles navigation, [app/results.py](app/results.py)
   displays the answer and [app/views.py](app/views.py) holds the other five screens.

```text
Question → Understand ↔ Clarify (optional)
               ↓
             Plan → Supervisor → Specialists → Collect
                        ↑                         │
                        ├── more pending tasks ───┤
                        │                         ↓
                        └── one new task ← Critic ← Verify
                                             ↓        ↓
                                           Report ←───┘
```

The initial plan contains up to 12 tasks. Each task runs after its prerequisites
finish. Independent specialists can run together. Set `MAX_PARALLEL_TASKS=1`
in `.env` to run one task at a time on a smaller laptop. Blocked dependencies
appear in **Run details**.

### How a follow-up works

1. The verifier checks the evidence collected so far. If the answer has enough
   support, the graph goes straight to the report.
2. If a gap remains, the critic can request one targeted task. For example, a
   benchmark with computed means but no matching paper needs an academic search.
   The supervisor keeps the completed tasks and reuses the calculated values.
3. Repeated passages from the same source count once. The graph stops if the
   critic declines, no permitted new task remains, the follow-up brings no new
   evidence, or the **Options** limit is reached.
4. Check **Run details** for the tasks, evidence gaps and stopping reason. A
   missing comparison still leaves the supported measurements in the report.

| Agent | What to look for |
| --- | --- |
| [Query understanding](src/agents/planning.py) | `understand_query` identifies the intent and any missing details. |
| [Research planner](src/agents/planning.py) | `make_plan` builds tasks for the available sources. |
| [Supervisor](src/agents/planning.py) | `supervise` picks the agents for this round. Each `Send` starts one branch. |
| [Document search](src/agents/specialists.py) | `search_documents` uses [FAISS](src/tools/rag.py) to find passages with page numbers. |
| [Web research](src/agents/specialists.py) | `search_web` filters [DuckDuckGo results](src/tools/web_search.py). |
| [Academic research](src/agents/specialists.py) | `search_papers` collects [arXiv and Semantic Scholar abstracts](src/tools/academic_search.py). |
| [Data analysis](src/agents/specialists.py) | `analyze_data` computes [Pandas statistics](src/tools/python_executor.py). |
| [Verification](src/agents/verification.py) | `verify` checks the topic, claim text and citation against the original evidence. |
| [Critic](src/agents/critic.py) | `review` selects one eligible follow-up or stops the investigation. |
| [Report](src/agents/report.py) | `write_report` uses supported claims and discloses limitations. |

### Follow the same example without Streamlit

Run this from the project root after syncing dependencies. This example uses no
provider keys when you leave them blank in your environment and `.env`.

```python
from src.state import create_initial_state
from src.workflow import build_workflow

question = create_initial_state(
    "What is the mean latency?",
    uploaded_documents=[{"file_path": "latency.csv", "file_type": "csv"}],
    allowed_agents=["data_analysis"],
    max_iterations=1,
)
graph = build_workflow()
result = graph.invoke(question)
print(result["verified_claims"])
print(result["completion_status"])
```

## Important behavior

- [SQLite checkpoints](src/memory.py) save research steps by thread. A new question
  clears prior evidence. A clarification resumes the existing question with
  `Command(resume=...)`. A refinement keeps evidence from the current question.
- [Model setup](src/llm.py) tries one provider at a time and validates its answer
  before accepting it. An invalid answer triggers the next attempt. [Prompts](src/prompts.py) define what each model call does.
- Verification checks source support. It cannot establish whether a source is true.
  [Comparisons](src/agents/comparisons.py) check simple measurements with the same
  subject and statistic, plus otherwise identical statements with a direct negation.
  Time conversions support `ns`, `µs`, `μs`, `us`, `ms`, `s` and `min`. Other units
  must match exactly. The checks can miss paraphrases and complex conditions.
  Grouped or filtered spreadsheet results are excluded from automatic comparisons.
- For ordinary questions, the [report agent](src/agents/report.py) uses the model to prioritize verified
  findings. Each selection must point to its own evidence. The app renders the
  original findings, comparisons and references. An invalid selection keeps the
  original order and adds a warning. Failed runs cannot be downloaded.
- Custom calculations accept one assignment such as
  `result = df['latency'].mean()`. The evaluator permits selected in-memory operations.
- [File handling](src/tools/document_tools.py) validates uploads and creates report
  files. Local data folders are created when needed. The embedding model loads
  on demand and defaults to CPU. Each document index has its own passages.
- [Metrics](src/metrics.py) covers citations, retrieval quality and optional token tracking.

## Check your changes

```powershell
uv run pytest tests/test_response_quality.py tests/test_grounding_and_reports.py
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The [response checks](tests/test_response_quality.py) run the graph with small,
synthetic inputs. The full suite also exercises the interface and integrations.

| Check | Expected result |
| --- | --- |
| CSV or Excel column with 10, 20, 30 | Mean 20, maximum 30 and a citation to the current file |
| Two notes saying “Turbine output was 42 kW.” and “Turbine output was 52 kW.” | Two sources and an explicit disagreement |
| Two files with the same sentence | One finding with both citations when comparing files |
| Search snippet or paper title without text | Listed as a lead, excluded from verified findings |
| Benchmark with a missing paper | Keep the local measurements and disclose the gap |
| Unrelated question or broken upload | No invented findings |
| Four source presets | Only permitted specialists contribute evidence |
| Reopen a chat or resume clarification | Previous messages remain available, fresh questions use fresh evidence |

Tests use local fixtures and disable model credentials. Live checks require a
network connection and can incur provider charges. For a manual check, repeat
the local example, inspect the cited passage or calculation and compare it with
the downloaded report. Test **Web & papers** separately with a public query.
Check each source and any provider warnings in **Run details**.

Start with
[the workflow tests](tests/test_graph_workflow.py) for routing examples and
[the verification tests](tests/test_grounding_and_reports.py) for evidence checks.
The dependency list lives in `pyproject.toml` and exact versions in `uv.lock`.
If a hosting service requires a pip file, generate it with
`uv export --locked --no-dev --no-hashes -o requirements.txt`.

## Evaluation status and known limitations

**Offline benchmark (`data/exports/quality-v2/mvp-validation.review.csv`)** — run with
model calls disabled, synthetic fixtures, and cached public passages:

- **Structural checks:** `48/48` pass (up from `25/48` initial baseline)
- **Controlled output signals:** `42/42` present
- **Acceptance decisions:** `9 Pass` (`dataset-26..30`, `workflow-41`, `46`, `47`, `48`),
  `19 Pass (offline extractive)` (all 5 document cases plus covered web/paper/factcheck/workflow cases),
  `20 Needs fixture` (16 missing replay cache + 4 mismatched cache topics), `0 Fail`
- **Automated tests & lint:** `295 passed`, `ruff check app src tests` and
  `ruff format --check app src tests` clean (historical 13-case scorecard and 5-case
  recheck preserved untouched)

**Live evaluation status (`data/exports/quality-v2/live-final/`)** — staged 9-scenario
Groq evaluation using `28/55` approved requests (`27` unused; `18s` cooldown between
Stage 2/3 scenarios; `.env` untouched; cached public evidence + `rag.pdf`, `dpr.pdf`,
and `benchmark.csv`):

- **Provider fix verified:** Fixed nested `body["error"]["code"]` inspection in
  [src/llm.py](src/llm.py) and routed `Article` synthesis directly through Groq JSON mode
  to eliminate `tool_use_failed` HTTP 400 loops. Stage 2 achieved `10/10` counted calls
  `ok` (`0` HTTP 400s, `0` HTTP 429s).
- **Stage 1 (11 calls):** `live-01-iaf` verified 9 claims with live `VerificationSchema`,
  `CriticReviewSchema`, and `SourceReview`; `live-05-rag-pdf` hit transient 429 TPM rate
  limit before cooldown was added.
- **Stage 2 (12 calls incl. 2 JSON-mode):** `live-03-frameworks` verified 11 claims
  (LangGraph + CrewAI table; AutoGen honestly marked `Unverified`), `live-06-rag-vs-dpr`
  verified 8 claims citing both `rag.pdf` and `dpr.pdf`, `live-04-literature` returned
  abstract-only paper table (`arxiv_2503.23013v2`), `live-08-factcheck` returned
  `Insufficient evidence for a universal claim`.
- **Stage 3 (5 calls):** `live-07-combined-csv` computed `top_20_accuracy_pct` mean `79.0`
  and `latency_ms` mean `20.0` with an explicit missing-paper warning; `live-09-followup`
  resolved *"its"* → *"Limitations of hybrid retrieval and reranking in RAG systems"*
  and excluded 27 unverified passages instead of hallucinating.
- **Honest gap:** All 9 live runs finished `degraded` — live **verification**,
  **critique**, **intent/scope**, and **source review** succeeded, and `explain_findings()`
  conservatively fell back to labeled cited findings whenever draft prose failed strict
  evidence-matching checks. Subjective `/5` human scores remain unfilled.

**Known limitations:**

- **Single-user local deployment only:** SQLite checkpoints and Streamlit session state
  provide local thread isolation on `127.0.0.1`, not multi-user authentication. Do not
  deploy this server publicly.
- **Offline vs live synthesis:** With no API key or during provider outages, the app
  returns explicitly labeled extractive findings rather than synthesized prose.
- **Hardware guidance:** On 8 GB RAM laptops, set `MAX_PARALLEL_TASKS=1` in `.env` when
  running local BGE indexing alongside other applications.
- **Windows FAISS note:** If `pytest` ever reports a transient `0xc0000008`
  (`STATUS_INVALID_HANDLE`) during `faiss/swigfaiss.py` import, rerun sequentially in a
  clean process with no concurrent Python/FAISS processes.

## Five-minute interview demo

1. **Architecture overview (30s):** Show the LangGraph workflow (`Understand → Plan →
   Supervisor → Parallel Specialists → Verify → Critic → Report`) and explain why
   deterministic Python rules handle routing, math, and citation checks.
2. **Dataset analysis (60s):** Attach `research_quality_pack/fixtures/sales.csv` in
   **Files only** → ask *"Calculate total recorded sales"* (`1000.0`, 5 recorded,
   1 missing) and *"Compare regional recorded sales"* (`North 550`, `South 450`).
3. **Multi-document RAG & comparison (60s):** Attach `study_a.txt` and `study_b.txt` →
   ask *"Compare study A and B"* (`70%` vs `85%`, `15 percentage points`, separate
   document citations) → open **Sources** and export PDF/DOCX.
4. **Safety & failure honesty (60s):** Point to **Run details** to show verified claims,
   coverage gaps, bounded follow-up rounds, and AST-restricted Pandas execution.
5. **Persistent workspace (60s):** Switch to **All chats** (chronological groups,
   search, rename, delete confirmation) and **Saved reports** (**Open chat**, export,
   and **Delete version** without rerunning research).
