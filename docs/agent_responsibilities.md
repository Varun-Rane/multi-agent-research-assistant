# Specialized Agent Responsibilities

This system implements **ten specialized agents**, each with a focused contract, explicit state inputs/outputs, and clear boundaries between LLM reasoning and deterministic Python logic.

---

## Agent 1: Query Understanding Agent (`src/agents/query_understanding.py`)
- **Mode:** LLM-backed structured extraction (with deterministic validation via Pydantic).
- **Responsibilities:**
  - Identify user intent (exploratory survey, comparison, factual verification, data analysis, literature review).
  - Detect research domain, key entities, time constraints, and output requirements.
  - Detect ambiguity or missing essential parameters and generate clarification questions when needed.
- **Reads:** `user_query`, `conversation_history`, `uploaded_documents`.
- **Writes:** `structured_query`, `completion_status` (if clarification is required).

## Agent 2: Research Planning Agent (`src/agents/research_planner.py`)
- **Mode:** LLM-backed planner + deterministic dependency validation.
- **Responsibilities:**
  - Decompose `structured_query` into discrete subtasks with expected outputs.
  - Assign each subtask to one of the execution agents (`knowledge`, `web`, `academic`, `data_analysis`).
  - Mark task dependencies and parallelizable groups (`can_run_parallel`).
  - Incorporate `critic_feedback` and `unsupported_claims` during refinement iterations.
- **Reads:** `structured_query`, `uploaded_documents`, `critic_feedback`, `unsupported_claims`, `research_iteration`.
- **Writes:** `research_plan`, `selected_agents`.

## Agent 3: Supervisor Agent (`src/agents/supervisor.py`)
- **Mode:** Deterministic routing policy (with optional LLM fallback for ambiguous recovery).
- **Responsibilities:**
  - Inspect pending subtasks in `research_plan` and available artifacts (uploaded docs/CSVs).
  - Route independent tasks in parallel via LangGraph conditional edges / `Send`.
  - Track retries for transient failures and enforce `max_iterations`.
  - Decide when evidence collection is ready for verification.
- **Reads:** `research_plan`, `agent_execution_results`, `research_iteration`, `errors`.
- **Writes:** `current_route`, `selected_agents`, `research_iteration`.

## Agent 4: Knowledge Base / RAG Agent (`src/agents/knowledge_agent.py`)
- **Mode:** Deterministic FAISS retrieval + LLM-grounded synthesis (strictly constrained to context).
- **Responsibilities:**
  - Retrieve relevant chunks across multiple uploaded PDF/TXT/MD documents.
  - Preserve exact document filenames, chunk IDs, and page references.
  - Refuse to extrapolate answers not grounded in retrieved context.
- **Reads:** `research_plan`, `uploaded_documents`.
- **Writes:** `rag_evidence`, `sources`, `agent_execution_results`.

## Agent 5: Web Research Agent (`src/agents/web_research_agent.py`)
- **Mode:** Deterministic search/scraping + LLM relevance filtering/summarization.
- **Responsibilities:**
  - Query DuckDuckGo (or configured free search adapter) with focused subqueries.
  - Extract clean page text, preserve titles, URLs, and retrieval timestamps.
  - Filter low-signal/irrelevant pages and score source credibility transparently.
- **Reads:** `research_plan`, `structured_query`.
- **Writes:** `web_evidence`, `sources`, `agent_execution_results`.

## Agent 6: Academic Research Agent (`src/agents/academic_agent.py`)
- **Mode:** Deterministic arXiv / Semantic Scholar API querying + LLM methodology/finding synthesis.
- **Responsibilities:**
  - Search academic literature via arXiv and Semantic Scholar APIs.
  - Collect paper titles, authors, publication dates, venue/arXiv IDs, abstracts, and links.
  - Summarize methodologies, datasets, and empirical findings.
- **Reads:** `research_plan`, `structured_query`.
- **Writes:** `academic_evidence`, `sources`, `agent_execution_results`.

## Agent 7: Data Analysis Agent (`src/agents/data_analysis_agent.py`)
- **Mode:** Deterministic Pandas/NumPy profiling + restricted execution environment + LLM interpretation.
- **Responsibilities:**
  - Load validated CSV and Excel files (`openpyxl`/`pandas`).
  - Compute descriptive statistics, group comparisons, correlations, and trends.
  - Return structured tables and verifiable numeric findings without unrestricted OS command execution.
- **Reads:** `research_plan`, `uploaded_documents`.
- **Writes:** `data_analysis_results`, `sources`, `agent_execution_results`.

## Agent 8: Evidence Verification Agent (`src/agents/verification_agent.py`)
- The verifier checks extractive claims against registered passages and computed facts. It can use a structured LLM review to select claims and flag contradictions.
- **Responsibilities:**
  - Extract factual claims from collected evidence.
  - Map each claim to supporting/conflicting source IDs.
  - Classify claims as `verified`, `partially_supported`, or `unsupported`.
  - Detect cross-source contradictions and flag stale/outdated claims.
  - Signal whether collected evidence is sufficient or requires further research.
- A verified claim matches relevant material in a cited source. Source accuracy still requires independent review.
- **Reads:** `rag_evidence`, `web_evidence`, `academic_evidence`, `data_analysis_results`, `sources`.
- **Writes:** `verified_claims`, `unsupported_claims`, `contradictions`, `current_route`.

## Agent 9: Critical Review Agent (`src/agents/critic_agent.py`)
- **Mode:** Independent LLM reviewer (distinct adversarial system prompt).
- **Responsibilities:**
  - Independently audit collected findings, verification gaps, and contradictions.
  - Identify missing perspectives, selection bias, weak arguments, and unfair comparisons.
  - Recommend concrete follow-up subtasks for the Research Planning Agent.
- **Reads:** `structured_query`, `verified_claims`, `unsupported_claims`, `contradictions`, `sources`.
- **Writes:** `critic_feedback`, `research_iteration`.

## Agent 10: Report Generation Agent (`src/agents/report_agent.py`)
- **Mode:** LLM synthesis (grounded strictly in `verified_claims` & `sources`) + deterministic PDF/DOCX exporters.
- **Responsibilities:**
  - Produce a cohesive report with Executive Summary, Detailed Sections, Comparison Tables, Limitations/Contradictions, and Citations.
  - Explicitly note any unverified claims or remaining gaps.
  - Export clean Markdown, PDF (`fpdf2`), and DOCX (`python-docx`) artifacts.
- **Reads:** `structured_query`, `verified_claims`, `unsupported_claims`, `contradictions`, `data_analysis_results`, `sources`.
- **Writes:** `final_answer`, `completion_status`.
