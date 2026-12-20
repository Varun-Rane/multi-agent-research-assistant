"""LangGraph conversation persistence checkpointer utilities."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from src.utils.logging_config import get_logger

logger = get_logger("memory.checkpointer")

DEFAULT_CHECKPOINT_DB = "data/checkpoints.sqlite"


def get_memory_checkpointer() -> InMemorySaver:
    """Create an ephemeral in-memory checkpointer (useful for tests)."""
    return InMemorySaver()


def get_sqlite_checkpointer(db_path: str | Path | None = None) -> SqliteSaver:
    """Create a thread-safe SQLite checkpointer for conversation persistence.

    Args:
        db_path: Path to SQLite database file. Defaults to ``CHECKPOINT_DB_PATH``
            env var or ``data/checkpoints.sqlite``.

    Returns:
        Configured :class:`SqliteSaver` instance.
    """
    resolved = Path(db_path or os.getenv("CHECKPOINT_DB_PATH", DEFAULT_CHECKPOINT_DB))
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    logger.debug("Initialized SQLite checkpointer at %s", resolved)
    return saver


def make_thread_config(thread_id: str) -> RunnableConfig:
    """Build the LangGraph runnable config dictionary for a conversation thread."""
    cleaned = thread_id.strip()
    if not cleaned:
        raise ValueError("thread_id must be a non-empty string.")
    return {"configurable": {"thread_id": cleaned}}


def list_thread_history(
    checkpointer: BaseCheckpointSaver[Any],
    thread_id: str,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return lightweight checkpoint metadata snapshots for a conversation thread."""
    config = make_thread_config(thread_id)
    snapshots: list[dict[str, Any]] = []
    for item in checkpointer.list(config, limit=limit):
        checkpoint = item.checkpoint
        channel_values = checkpoint.get("channel_values", {})
        snapshots.append(
            {
                "checkpoint_id": checkpoint.get("id"),
                "timestamp": checkpoint.get("ts"),
                "user_query": channel_values.get("user_query", ""),
                "completion_status": channel_values.get("completion_status", ""),
                "research_iteration": channel_values.get("research_iteration", 0),
            }
        )
    return snapshots
