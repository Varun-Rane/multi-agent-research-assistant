"""Tests for Streamlit frontend components, helpers, and 6-section app rendering."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.components.sidebar import SECTIONS
from app.components.state_helpers import (
    build_mode_handlers,
    export_report_files,
    format_agent_status_rows,
    prepare_research_state,
    sanitize_filename,
    save_uploaded_bytes,
)


def test_sanitize_and_save_uploaded_bytes(tmp_path: Path) -> None:
    assert sanitize_filename("../../evil name?.txt") == "evil_name_.txt"

    meta = save_uploaded_bytes("notes.txt", b"Hello RAG world", upload_dir=tmp_path)
    assert meta["file_name"] == "notes.txt"
    assert meta["file_type"] == "txt"
    assert Path(meta["file_path"]).is_file()

    with pytest.raises(ValueError, match="Unsupported file extension"):
        save_uploaded_bytes("malware.exe", b"MZ", upload_dir=tmp_path)


def test_mode_handlers_and_status_formatting() -> None:
    state = prepare_research_state(
        "Test query",
        mode_name="Document & Data Focused",
        uploaded_documents=[{"file_name": "doc.txt", "file_type": "txt"}],
    )
    assert state["max_iterations"] == 2

    handlers = build_mode_handlers("Document & Data Focused")
    assert handlers is not None and handlers.supervisor is not None
    sup_out = handlers.supervisor(
        {
            "research_plan": [
                {"task_id": "1", "agent": "web", "status": "pending"},
                {"task_id": "2", "agent": "knowledge", "status": "pending"},
            ]
        }
    )
    assert sup_out["selected_agents"] == ["knowledge"]

    rows = format_agent_status_rows(
        {
            "agent_execution_results": [
                {"agent": "web", "status": "completed", "results_kept": 4}
            ]
        }
    )
    assert rows == [{"Agent": "web", "Status": "completed", "Summary": "results_kept=4"}]


def test_export_report_files(tmp_path: Path) -> None:
    files = export_report_files(
        "# Title\n\n- Point A [s1]",
        base_name="My Report!",
        export_dir=tmp_path,
    )
    assert set(files.keys()) == {"md", "pdf", "docx"}
    for path in files.values():
        assert path.is_file() and path.stat().st_size > 0


def test_streamlit_app_renders_all_six_sections() -> None:
    assert len(SECTIONS) == 6
    app_path = Path(__file__).resolve().parent.parent / "app" / "main.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception

    for section in SECTIONS:
        at.sidebar.radio[0].set_value(section).run()
        assert not at.exception
