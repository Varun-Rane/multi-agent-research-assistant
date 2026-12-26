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
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS chat_info (
            thread_id TEXT PRIMARY KEY, title TEXT, indexed_through TEXT
        );
        CREATE TABLE IF NOT EXISTS saved_reports (
            checkpoint_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL,
            question TEXT NOT NULL, created TEXT NOT NULL
        );
    """)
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
    names = dict(
        saver.conn.execute("SELECT thread_id,title FROM chat_info WHERE title IS NOT NULL")
    )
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
        item = cache[thread_id]
        chats.append(
            {**item, "title": names.get(thread_id, item["title"]), "question": item["title"]}
        )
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


def rename_chat(saver, thread_id, title):
    title = " ".join(title.split())
    if not title or len(title) > 120:
        raise ValueError("Use a title between 1 and 120 characters.")
    with saver.conn:
        saver.conn.execute(
            """INSERT INTO chat_info(thread_id,title) VALUES (?,?)
                            ON CONFLICT(thread_id) DO UPDATE SET title=excluded.title""",
            (thread_id, title),
        )


def delete_chats(saver, thread_ids):
    """Remove only the chats shown when the user confirmed the deletion."""
    keys = [(t,) for t in thread_ids]
    with saver.conn:
        for table in ("saved_reports", "chat_info", "writes", "checkpoints"):
            saver.conn.executemany(f"DELETE FROM {table} WHERE thread_id=?", keys)


def list_reports(saver, chats):
    """Index finished versions on first library access. Leave report text in the checkpoint."""
    indexed = dict(saver.conn.execute("SELECT thread_id,indexed_through FROM chat_info"))
    for chat in chats:
        thread, latest = chat["thread_id"], chat["id"]
        if indexed.get(thread) == latest:
            continue
        versions = []
        for item in saver.list(make_thread_config(thread)):
            checkpoint = item.checkpoint
            if checkpoint["id"] == indexed.get(thread):
                break
            state = checkpoint["channel_values"]
            if (
                item.metadata.get("source") == "loop"
                and state.get("final_answer")
                and state.get("verified_claims")
                and state.get("completion_status") in {"completed", "degraded"}
            ):
                versions.append((checkpoint["id"], thread, state["user_query"], checkpoint["ts"]))
        with saver.conn:
            saver.conn.executemany("INSERT OR IGNORE INTO saved_reports VALUES (?,?,?,?)", versions)
            saver.conn.execute(
                """INSERT INTO chat_info(thread_id,indexed_through) VALUES (?,?)
                          ON CONFLICT(thread_id) DO UPDATE
                          SET indexed_through=excluded.indexed_through
                          """,
                (thread, latest),
            )
    return saver.conn.execute("""SELECT checkpoint_id,thread_id,question,created
                         FROM saved_reports ORDER BY checkpoint_id DESC""").fetchall()


def open_report(saver, version):
    row = saver.conn.execute(
        "SELECT thread_id FROM saved_reports WHERE checkpoint_id=?", (version,)
    ).fetchone()
    if row:
        config = make_thread_config(row[0])
        config["configurable"]["checkpoint_id"] = version
        checkpoint = saver.get(config)
        if checkpoint:
            return checkpoint["channel_values"]
    return None


def delete_report(saver, version):
    """Deleting a library entry preserves the original conversation."""
    with saver.conn:
        saver.conn.execute("DELETE FROM saved_reports WHERE checkpoint_id=?", (version,))
