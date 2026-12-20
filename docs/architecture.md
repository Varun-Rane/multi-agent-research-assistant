# System Architecture

## 1. Design Philosophy

The **Autonomous Multi-Agent Research & Intelligence System** is designed as a stateful, verifiable, and modular multi-agent application powered by **LangGraph**. Rather than chaining independent prompt calls, the system models research as a **directed cyclic graph** with typed shared state, explicit evidence provenance, deterministic verification helpers, and bounded self-correction loops.

### Key Engineering Principles

1. **State-First Orchestration:** All agents communicate exclusively through a shared typed `ResearchState` (`TypedDict`) with `Annotated` reducers so parallel updates merge deterministically without race conditions.
2. **Deterministic Where Appropriate:** Not every step needs an LLM. File validation, FAISS similarity search, statistical data summaries, citation matching, and loop-bound checks are implemented in deterministic Python functions.
3. **Replaceable Providers:** LLM providers (Groq primary, Hugging Face fallback) and search backends (DuckDuckGo, arXiv, Semantic Scholar) sit behind clean adapter interfaces in `src/llm/` and `src/tools/`.
4. **Hardware-Conscious Footprint:** Designed to run smoothly on **8 GB RAM / NVIDIA GTX 1650 (4 GB VRAM)** laptops by delegating large LLM reasoning to free-tier APIs (Groq / HF Inference) while running compact embeddings (`BAAI/bge-small-en-v1.5`) and `faiss-cpu` locally.
5. **Provenance & Epistemic Honesty:** Every evidence record preserves source metadata (`source_id`, title, URL or filename + page number, retrieval timestamp, credibility score). LLM-based verification assists claim checking and flags gaps, without claiming mathematical proof of truth.
6. **Data analysis** uses fixed Pandas profiling functions on validated uploads. The optional expression runner interprets a small set of in-memory operations.

---

## 2. Layered System Architecture

```mermaid
flowchart TD
    UI["Streamlit Frontend (app/)"] --> Graph["LangGraph Orchestration (src/graph/)"]
    Graph --> Agents["10 Specialized Agents (src/agents/)"]
    Agents --> LLM["LLM Abstraction Layer (src/llm/)"]
    Agents --> Tools["Research & Data Tools (src/tools/)"]
    Agents --> RAG["Document RAG Pipeline (src/rag/)"]
    Graph --> Memory["SQLite Checkpointer (src/memory/)"]
    Graph --> Utils["Logging & Cost Tracker (src/utils/)"]
    Graph --> Eval["Retrieval & Grounding Eval (src/evaluation/)"]

    LLM --> Groq["Groq API (Primary)"]
    LLM --> HF["Hugging Face API (Fallback)"]
    RAG --> PyMuPDF["PyMuPDF + Splitters"]
    RAG --> ST["Sentence Transformers (CPU)"]
    RAG --> FAISS["FAISS Index"]
    Tools --> DDG["DuckDuckGo Search"]
    Tools --> ArXiv["arXiv / Semantic Scholar"]
    Tools --> Sandbox["Restricted Pandas/NumPy"]
```

---

## 3. Package Responsibilities

| Package | Responsibility |
| --- | --- |
| `app/` | Streamlit UI (`main.py`) and modular view components for chat, uploads, progress tracking, verification review, history, and export. |
| `src/graph/` | `ResearchState` definition (`state.py`), graph node wrappers (`nodes.py`), conditional routing (`routing.py`), and compiled `StateGraph` (`workflow.py`). |
| `src/agents/` | The 10 specialized agents: Query Understanding, Research Planner, Supervisor, Knowledge/RAG, Web Research, Academic Research, Data Analysis, Verification, Critical Review, and Report Generation. |
| `src/tools/` | External search wrappers (`web_search.py`, `academic_search.py`), safe document/export utilities (`document_tools.py`), and restricted Pandas execution (`python_executor.py`). |
| `src/rag/` | PDF/TXT ingestion (`loader.py`), recursive chunking (`chunker.py`), Sentence Transformers embeddings (`embeddings.py`), FAISS persistence (`vector_store.py`), and metadata-preserving retrieval (`retriever.py`). |
| `src/llm/` | Provider-agnostic LLM factory (`model.py`) with retry/fallback logic and centralized structured prompts (`prompts.py`). |
| `src/memory/` | Thread-scoped SQLite checkpointer (`checkpointer.py`) supporting conversation memory and Human-in-the-Loop (HITL) resume. |
| `src/evaluation/` | Retrieval quality metrics (`retrieval_metrics.py`) and answer grounding/citation coverage evaluation (`answer_evaluation.py`). |
| `src/utils/` | Structured logging (`logging_config.py`) and token/latency telemetry (`cost_tracker.py`). |

---

## 4. Shared State & Reducers (`ResearchState`)

Parallel specialists append evidence and execution records within a run. The source reducer deduplicates citations. The `start_research` node uses LangGraph `Overwrite` to clear these channels for every new request, including retries on a reused thread. Conversation history is a snapshot supplied with the request. Resuming an interrupt and refining the plan both bypass initialization.

- **Control & Planning Fields:** `user_query`, `structured_query`, `research_plan`, `current_route`, `selected_agents`, `research_iteration`, `max_iterations`, `completion_status`, `requires_human_approval`.
- **Accumulated Evidence Fields (Reducers):** `rag_evidence`, `web_evidence`, `academic_evidence`, `data_analysis_results`, `agent_execution_results`, `sources`, `errors`.
- **Verification & Output Fields:** `verified_claims`, `unsupported_claims`, `contradictions`, `critic_feedback`, `final_answer`, `report_artifacts`.
- **Memory & Inputs:** `conversation_history`, `uploaded_documents`.

---

## 5. Security & Reliability Guardrails

- **Secrets Management:** API keys loaded exclusively via `.env` / `pydantic-settings`; `.env` is excluded via `.gitignore`.
- **File Validation:** Strict allowlists (`.pdf`, `.txt`, `.md`, `.csv`, `.xlsx`) and configurable maximum upload size (`MAX_UPLOAD_FILE_MB`).
- The Data Analysis page accepts one assignment to `result`. Examples include `result = df.describe().to_dict()` and `result = np.mean(df['latency'])`. The interpreter accepts literal column names and selected functions and methods defined in `src/tools/python_executor.py`. It rejects arbitrary attributes, imports, callbacks, file operations, and multiple statements. It runs in-process and has no independent memory or CPU quota.
- Structured agents bind their Pydantic schema and validate each provider's output before chaining fallbacks. Hugging Face uses JSON schema mode. Failed calls record the exception class and the alternative used. The graph never supplies placeholder research findings when an agent fails to load.
- **Bounded Loops & Timeouts:** `MAX_RESEARCH_ITERATIONS` prevents infinite verification-critic cycles; HTTP/search calls enforce `REQUEST_TIMEOUT_SECONDS` and exponential backoff retries.
