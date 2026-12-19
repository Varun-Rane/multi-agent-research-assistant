"""Agent 3: Deterministic Supervisor Agent for routing and progress monitoring."""

from __future__ import annotations

import os
from typing import Any

from src.graph.state import ResearchState
from src.utils.logging_config import get_logger

logger = get_logger("agents.supervisor")


def run(state: ResearchState) -> dict[str, Any]:
    """Select runnable specialist agents from the plan while respecting dependencies.

    Uses deterministic Python routing rather than an LLM call for predictable,
    low-latency coordination.
    """
    plan = state.get("research_plan") or []
    max_parallel = int(os.getenv("MAX_PARALLEL_TASKS", "4"))

    completed_ids = {
        str(task.get("task_id"))
        for task in plan
        if task.get("status") == "completed"
    }

    runnable_agents: list[str] = []
    for task in plan:
        if task.get("status") == "completed":
            continue
        deps = task.get("dependencies") or []
        if any(dep not in completed_ids for dep in deps):
            continue

        agent = str(task.get("agent", "")).strip()
        if agent and agent not in runnable_agents:
            runnable_agents.append(agent)
            if len(runnable_agents) >= max_parallel:
                break

    logger.info("Supervisor selected agents: %s", runnable_agents)
    return {
        "selected_agents": runnable_agents,
        "current_route": "dispatch" if runnable_agents else "evidence_collector",
        "completion_status": "researching",
    }
