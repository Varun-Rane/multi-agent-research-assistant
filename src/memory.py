"""LangGraph conversation persistence checkpointer utilities."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver


def get_sqlite_checkpointer(db_path: str | Path | None = None) -> SqliteSaver:
    """Open the checkpoint database. The caller closes the connection."""
    resolved = Path(db_path or os.getenv("CHECKPOINT_DB_PATH", "data/checkpoints.sqlite"))
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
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


def list_chats(saver: SqliteSaver, cache: dict | None = None) -> list[dict]:
    """Read one title per thread. Keep only lightweight summaries between UI reruns."""
    if cache is None:
        cache = {}
    rows = saver.conn.execute(
        """SELECT thread_id, MAX(checkpoint_id) AS latest FROM checkpoints
           WHERE checkpoint_ns = '' GROUP BY thread_id ORDER BY latest DESC"""
    ).fetchall()
    chats = []
    for thread_id, latest in rows:
        if cache.get(thread_id, {}).get("id") != latest:
            checkpoint = saver.get(make_thread_config(thread_id))
            if not checkpoint:
                continue
            state = checkpoint["channel_values"]
            question = " ".join(state.get("user_query", "").split())
            if not question:
                continue
            cache[thread_id] = {
                "thread_id": thread_id,
                "id": latest,
                "title": question,
                "updated": checkpoint["ts"],
                "status": state.get("completion_status", "pending"),
            }
        chats.append(cache[thread_id])
    return chats


def chat_messages(saver: SqliteSaver, thread_id: str) -> list[dict[str, str]]:
    """Read only finished turns, including chats from before the history screen existed."""
    messages = []
    for item in saver.list(make_thread_config(thread_id)):
        # Each new graph input also contains a copy of the preceding result.
        if item.metadata.get("source") != "loop":
            continue
        state = item.checkpoint["channel_values"]
        if state.get("final_answer") and state.get("user_query"):
            messages.append({"role": "assistant", "content": state["final_answer"]})
            messages.append({"role": "user", "content": state["user_query"]})
    messages.reverse()
    return messages
