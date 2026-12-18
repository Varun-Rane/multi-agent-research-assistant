# Autonomous Multi-Agent Research & Intelligence System

A modular, stateful, and verifiable **Multi-Agent Research & Intelligence System** built with **LangGraph**, **LangChain**, **FAISS**, **Sentence Transformers**, **Groq / Hugging Face**, and **Streamlit**.

Instead of a single-prompt chatbot wrapper, this system coordinates **ten specialized agents** over a shared typed `ResearchState` graph with parallel evidence collection, claim-level verification, contradiction detection, bounded self-correction loops, human-in-the-loop checkpoints, and structured report export (Markdown, PDF, DOCX).

---

## Core Architecture Overview

1. **Query Understanding Agent** — Clarifies intent, domain, entities, constraints, and missing parameters.
2. **Research Planning Agent** — Decomposes the query into parallelizable subtasks and dependencies.
3. **Supervisor Agent** — Routes subtasks across execution workers, monitors retries, and enforces iteration bounds.
4. **Knowledge Base / RAG Agent** — Retrieves grounded chunks with filename and page citations from uploaded PDF/TXT/MD documents via FAISS.
5. **Web Research Agent** — Collects and filters live web sources via DuckDuckGo while preserving titles and URLs.
6. **Academic Research Agent** — Queries arXiv and Semantic Scholar for abstracts, authors, methodologies, and publication metadata.
7. **Data Analysis Agent** — Runs deterministic statistical analysis over CSV/Excel datasets via a restricted execution layer (Pandas/NumPy).
8. **Evidence Verification Agent** — Maps claims to collected evidence, flags unsupported/outdated claims, and detects contradictions.
9. **Critical Review Agent** — Independently audits findings for missing perspectives, weak comparisons, and research gaps.
10. **Report Generation Agent** — Synthesizes verified findings into structured reports with citations and exports to Markdown, PDF, and DOCX.

For detailed system design, see:
- [docs/architecture.md](docs/architecture.md)
- [docs/workflow.md](docs/workflow.md)
- [docs/agent_responsibilities.md](docs/agent_responsibilities.md)

---

## Technology Stack

- **Orchestration:** LangGraph (`StateGraph`, conditional routing, reducers, SQLite checkpointer)
- **LLM Integrations:** LangChain, Groq API (free-tier primary), Hugging Face Inference API (fallback)
- **RAG & Embeddings:** PyMuPDF, `langchain-text-splitters`, `sentence-transformers` (`BAAI/bge-small-en-v1.5`), `faiss-cpu`
- **External Research & Data:** DuckDuckGo Search, arXiv API, Semantic Scholar API, Pandas, NumPy
- **Frontend & Export:** Streamlit, `fpdf2`, `python-docx`
- **Validation & Testing:** Pydantic v2, Pytest, Ruff

> **Hardware Profile Note:** Configured by default for laptops with **8 GB RAM** and **4 GB VRAM (e.g., GTX 1650)** by using API-hosted LLMs (Groq / HF) alongside lightweight CPU embeddings (`BAAI/bge-small-en-v1.5`) and `faiss-cpu`.

---

## Project Structure

```text
Multiagent-Workflow/
├── app/                      # Streamlit UI & modular frontend components
│   ├── main.py
│   └── components/
├── src/
│   ├── agents/               # 10 specialized agent modules
│   ├── graph/                # ResearchState, graph nodes, routing, compiled workflow
│   ├── tools/                # Web, academic, document, and restricted Python tools
│   ├── rag/                  # Loader, chunker, embeddings, FAISS store, retriever
│   ├── llm/                  # Provider-agnostic LLM factory and prompt templates
│   ├── memory/               # Conversation-level LangGraph persistence
│   ├── evaluation/           # Retrieval and answer grounding metrics
│   └── utils/                # Structured logging and token/latency tracking
├── tests/                    # Unit and integration tests (Pytest)
├── data/                     # Local uploads, FAISS indexes, and report exports
├── docs/                     # Architecture, workflow, and agent specifications
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

---

## Quick Start (Local Development)

### 1. Create and Activate Virtual Environment (`uv`)

```powershell
# Install dependencies into .venv and sync with uv.lock
uv sync

# Activate the virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
```

### 2. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` and add your free-tier `GROQ_API_KEY` (from [console.groq.com](https://console.groq.com)) and optionally `HUGGINGFACEHUB_API_TOKEN`.

### 3. Run Tests

```powershell
uv run pytest
```

### 4. Run the Streamlit App (available in Milestone 9)

```powershell
uv run streamlit run app/main.py
```

---

## Development Roadmap

- [x] **Milestone 1:** Project foundation, environment setup, and architecture documentation
- [x] **Milestone 2:** LangGraph `ResearchState`, Query Understanding, Planner, Supervisor, and mock routing tests
- [x] **Milestone 3:** Document ingestion, Sentence Transformers embeddings, and FAISS RAG pipeline
- [x] **Milestone 4:** Web Research & Academic Research agents with metadata preservation
- [x] **Milestone 5:** Multi-agent parallel coordination, Data Analysis agent, bounded loops, and retries
- [x] **Milestone 6:** Claim-level Evidence Verification, Contradiction Detection, and Critical Review loop
- [x] **Milestone 7:** Report synthesis with citations and Markdown/PDF/DOCX export
- [x] **Milestone 8:** SQLite conversation persistence and Human-in-the-Loop approval checkpoints
- [x] **Milestone 9:** Streamlit multi-page research interface
- [ ] **Milestone 10:** Retrieval/grounding evaluation, latency tracking, and end-to-end live demo
