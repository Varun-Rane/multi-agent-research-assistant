# Research Desk

Research Desk helps you check a claim against documents, data, web pages and paper
abstracts. The Assistant brings the findings together in a report with citations.

## Which screen should I use?

| I want to… | Open | What I get |
| --- | --- | --- |
| Investigate a question across sources | **Assistant** | Findings with citations, limitations and an exportable report |
| Find where a document says something | **Documents** | Matching passages with file names, page numbers and similarity scores |
| Discover relevant studies | **Papers** | A combined list of arXiv and Semantic Scholar results with abstracts and links when available |
| Explore a spreadsheet | **Data analysis** | A table preview, missing values, statistics, correlations and restricted Pandas calculations |

**History** lists saved workflow steps by thread ID. **Settings** controls the model
provider and keys. Attach files directly in **Assistant** when you want them in a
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

For model responses, set `GROQ_API_KEY` in your local `.env`. A Hugging Face token
(`HUGGINGFACEHUB_API_TOKEN`) enables the alternate provider. Keep both keys private.
With no keys, the app uses rules and marks the run as limited. Web and paper searches
still need internet access. Document search downloads BGE-small on first use.

## Try one question

The mean latency in the sample dataset is 20.0, calculated from 10, 20 and 30.

1. In **Assistant**, choose **Files only** and attach [phase1_latency.csv](phase1_latency.csv).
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
Question → Understand → Plan → Supervisor
               ↑ ↓                ↓
            Clarify       Files / Web / Papers / Data
                                  ↓
                            Collect evidence
                                  ↓
                   Plan ← Critic ← Verify → Report
```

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
| [Critic](src/agents/critic.py) | `review` records gaps for the next planning round. The iteration limit stops the loop. |
| [Report](src/agents/report.py) | `write_report` uses supported claims and discloses limitations. |

### Follow the same example without Streamlit

Run this from the project root after syncing dependencies. This example uses no
provider keys when you leave them blank in your environment and `.env`.

```python
from src.state import create_initial_state
from src.workflow import build_workflow

question = create_initial_state(
    "What is the mean latency?",
    uploaded_documents=[{"file_path": "phase1_latency.csv", "file_type": "csv"}],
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
  A failed run cannot be downloaded from the app.
- Custom calculations accept one assignment such as
  `result = df['latency'].mean()`. The evaluator permits selected in-memory operations.
- [File handling](src/tools/document_tools.py) validates uploads and creates report
  files. Local data folders are created when needed. The embedding model loads
  on demand and defaults to CPU. Each document index has its own passages.
- [Metrics](src/metrics.py) covers citations, retrieval quality and optional token tracking.

## Check your changes

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Tests use local fixtures and disable model credentials. Start with
[the workflow tests](tests/test_graph_workflow.py) for routing examples and
[the verification tests](tests/test_grounding_and_reports.py) for evidence checks.
The dependency list lives in `pyproject.toml` and exact versions in `uv.lock`.
If a hosting service requires a pip file, generate it with
`uv export --locked --no-dev --no-hashes -o requirements.txt`.
