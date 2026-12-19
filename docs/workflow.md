# Multi-Agent Workflow Specification

## 1. End-to-End Execution Graph

The LangGraph `StateGraph` orchestrates research through sequential planning, parallel evidence gathering, verification, optional self-correction, and report synthesis:

```mermaid
flowchart TD
    Start(["USER QUERY"]) --> QU["1. Query Understanding Agent"]
    QU -->|"Clarification Needed"| HITL_Clarify(["Human Clarification / Interrupt"])
    HITL_Clarify --> QU
    QU -->|"Structured Query Ready"| RP["2. Research Planning Agent"]
    RP -->|"Optional Plan Approval"| Sup["3. Supervisor Agent"]

    Sup -->|"Parallel / Conditional Dispatch"| RAG["4. Knowledge Base / RAG Agent"]
    Sup -->|"Parallel / Conditional Dispatch"| Web["5. Web Research Agent"]
    Sup -->|"Parallel / Conditional Dispatch"| Acad["6. Academic Research Agent"]
    Sup -->|"Parallel / Conditional Dispatch"| Data["7. Data Analysis Agent"]

    RAG --> Collect["Evidence Collection & Normalization"]
    Web --> Collect
    Acad --> Collect
    Data --> Collect

    Collect --> Verif["8. Evidence Verification Agent"]
    Verif --> Gate{"Evidence Sufficient?"}

    Gate -->|"NO & iter < max_iterations"| Critic["9. Critical Review Agent"]
    Critic -->|"Refinement Tasks"| RP

    Gate -->|"YES or iter >= max_iterations"| Synth["Research Synthesis"]
    Synth --> Report["10. Report Generation Agent"]
    Report --> End(["FINAL RESEARCH REPORT"])
```

---

## 2. Step-by-Step Control Flow

### Phase 1: Understanding & Planning
1. **Query Understanding (`query_understanding`):** Parses intent, domain, entities, timeframe constraints, and ambiguity. If essential scope is missing, it flags `needs_clarification` and surfaces targeted questions via Human-in-the-Loop.
2. **Research Planning (`research_planner`):** Produces a structured plan of subtasks, each tagged with the target specialist agent, dependency list, `can_run_parallel` flag, and expected output schema. On refinement iterations, it incorporates `critic_feedback` and `unsupported_claims`.

### Phase 2: Supervised Evidence Collection
3. **Supervisor (`supervisor`):** Inspects the active research plan and current inputs (e.g., whether documents or datasets were uploaded), determines which specialist agents to run, and dispatches independent tasks in parallel via LangGraph `Send` / conditional routing.
4. **Specialist Workers (`knowledge_agent`, `web_research_agent`, `academic_agent`, `data_analysis_agent`):**
   - Execute independently against their domain tools/retrievers.
   - Return normalized evidence items with preserved source metadata (`source_id`, title, URI/path, page/section, timestamp, credibility heuristic).
   - Catch transient errors locally and record structured error entries instead of crashing the entire graph.
5. **Evidence Collection (`evidence_collector`):** Aggregates outputs via `Annotated` state reducers, deduplicates sources, and updates `sources` and `agent_execution_results`.

### Phase 3: Verification & Self-Correction Loop
6. **Evidence Verification (`verification_agent`):**
   - Extracts candidate claims from collected evidence.
   - Cross-references each claim against retrieved sources.
   - Classifies claims as `verified`, `partially_supported`, or `unsupported`.
   - Detects contradictions across sources (e.g., conflicting statistics or dates) and flags potentially outdated claims.
7. **Sufficiency Gate (`route_after_verification`):**
   - Checks whether core subtasks have sufficient verified support and zero unresolved critical contradictions.
   - **If insufficient** and `research_iteration < max_iterations`: routes to **Critical Review Agent** (`critic_agent`), which identifies missing perspectives, biased comparisons, and concrete follow-up queries, then loops back to **Research Planner** with `research_iteration + 1`.
   - **If sufficient** or `research_iteration >= max_iterations`: proceeds to synthesis and report generation (explicitly disclosing any remaining gaps if the iteration cap was reached).

### Phase 4: Synthesis & Report Export
8. **Report Generation (`report_agent`):** Synthesizes verified findings into a structured report (Executive Summary, Key Findings, Comparison Tables, Contradictions & Limitations, Verified References), renders Markdown, and optionally exports PDF and DOCX artifacts.

---

## 3. Human-in-the-Loop (HITL) & Persistence

- **Checkpointing:** Every state transition is persisted via `SqliteSaver` (`src/memory/checkpointer.py`) keyed by `thread_id`, enabling session reload and research history replay.
- **Approval Gates:** High-impact or sensitive operations (clarifying ambiguous queries, approving large multi-source research plans, or executing optional dataset code/exports) can pause via LangGraph `interrupt()` and resume cleanly once the user confirms in Streamlit.
