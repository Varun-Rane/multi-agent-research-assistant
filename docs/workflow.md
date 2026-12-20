# Multi-Agent Workflow Specification

## 1. End-to-End Execution Graph

The LangGraph `StateGraph` orchestrates research through sequential planning, parallel evidence gathering, verification, optional self-correction, and report synthesis:

```mermaid
flowchart TD
    Start(["USER QUERY"]) --> Init["Reset run-specific state"]
    Init --> QU["1. Query Understanding Agent"]
    QU -->|"Clarification Needed"| HITL_Clarify(["Human Clarification / Interrupt"])
    HITL_Clarify --> QU
    QU -->|"Structured Query Ready"| RP["2. Research Planning Agent"]
    RP --> Sup["3. Supervisor Agent"]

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
   - Checks for a registered source and query terms in original document passages, web content, paper abstracts, or computed dataset facts. Specialist summaries alone cannot establish support.
   - Requires the claim to match a relevant passage from each retained citation, including units and numbers. This applies to both LLM and deterministic verification. Exact matching can miss paraphrases, and shared terms cannot establish factual accuracy.
   - Keeps partial and dated findings in `unsupported_claims` with their status and rationale. They do not count as verified. Model-reported contradictions require two traceable sources.
7. **Sufficiency Gate (`route_after_verification`):**
   - Checks whether core subtasks have sufficient verified support and zero unresolved critical contradictions.
   - **If insufficient** and `research_iteration < max_iterations`: routes to **Critical Review Agent** (`critic_agent`), which identifies missing perspectives, biased comparisons, and concrete follow-up queries, then loops back to **Research Planner** with `research_iteration + 1`.
   - **If sufficient** or `research_iteration >= max_iterations`: proceeds to synthesis and report generation (explicitly disclosing any remaining gaps if the iteration cap was reached).

### Phase 4: Synthesis & Report Export
8. **Report generation** uses verified claims and their sources. Without verified findings it skips generative synthesis. Missing or invalid report citations trigger the deterministic template. Warnings appear in the report before export and in the Streamlit diagnostics.

| Final `completion_status` | Meaning |
| --- | --- |
| `completed` | Verified findings were available and synthesis finished without a recorded fallback or unresolved issue. |
| `degraded` | A fallback ran, coverage was incomplete, or verification found insufficient support. Check the limitations before relying on the report. |
| `failed` | The report node failed, or an agent failed and no verified findings were available. |

---

## 3. Human-in-the-Loop (HITL) & Persistence

- **Checkpointing:** Every state transition is persisted via `SqliteSaver` (`src/memory/checkpointer.py`) keyed by `thread_id`, enabling session reload and research history replay.
- With clarification enabled, an ambiguous request pauses via `interrupt()`. Resume with `Command(resume=...)` on the same thread. Start a separate request with `create_initial_state(...)` to supply the current query, uploads and conversation history.
