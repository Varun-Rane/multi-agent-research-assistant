"""Tests for Streamlit frontend components, helpers, and 6-section app rendering."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.assistant import RESEARCH_MODES
from app.main import SECTIONS
from app.results import format_agent_status_rows
from src.agents.planning import supervise
from src.tools.document_tools import export_report_files, sanitize_filename, save_uploaded_bytes


def test_sanitize_and_save_uploaded_bytes(tmp_path: Path) -> None:
    assert sanitize_filename("../../evil name?.txt") == "evil_name_.txt"

    meta = save_uploaded_bytes("notes.txt", b"Hello RAG world", upload_dir=tmp_path)
    assert meta["file_name"] == "notes.txt"
    assert meta["file_type"] == "txt"
    assert Path(meta["file_path"]).is_file()

    with pytest.raises(ValueError, match="Unsupported file extension"):
        save_uploaded_bytes("malware.exe", b"MZ", upload_dir=tmp_path)


def test_mode_handlers_and_status_formatting() -> None:
    files = RESEARCH_MODES["Files only"]
    assert files["passes"] == 2
    sup_out = supervise(
        {
            "allowed_agents": files["agents"],
            "research_plan": [
                {"task_id": "1", "agent": "web", "status": "pending"},
                {"task_id": "2", "agent": "knowledge", "status": "pending"},
            ],
        }
    )
    assert sup_out["selected_agents"] == ["knowledge"]

    rows = format_agent_status_rows(
        {"agent_execution_results": [{"agent": "web", "status": "completed", "results_kept": 4}]}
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

    assert [link.value for link in at.sidebar.page_link] == list(SECTIONS)
    assert at.chat_input(key="research_question")
    for section, (render, _) in SECTIONS.items():
        if section == "Assistant":
            continue
        page = AppTest.from_string(
            f"import streamlit as st\nfrom {render.__module__} import {render.__name__}\n"
            f"st.session_state['thread_id'] = 'test'\n{render.__name__}()",
            default_timeout=15,
        ).run()
        assert not page.exception
        assert page.title


def test_research_view_displays_degradation_and_clears_previous_state(tmp_path, monkeypatch):
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "ui.sqlite"))
    app_path = Path(__file__).resolve().parent.parent / "app" / "main.py"
    at = AppTest.from_file(str(app_path), default_timeout=25).run()
    at.selectbox(key="research_mode").select("Files only").run()
    at.session_state["uploaded_docs_meta"] = [{"file_name": "removed.txt"}]
    at.chat_input(key="research_question").set_value("Compare retrieval methods").run()
    assert not at.exception
    state = at.session_state["last_research_state"]
    assert state["completion_status"] == "degraded"
    assert state["uploaded_documents"] == []
    assert "prepared_exports" not in at.session_state
    assert any("finished with limitations" in warning.value for warning in at.warning)
    assert not any("Zero runtime errors" in message.value for message in at.success)

    at.text_input(key="thread_id").set_value("another-thread").run()
    assert not at.exception
    assert at.session_state["last_research_state"] is None
    assert at.session_state["chat_messages"] == []


def test_failed_research_shows_error_instead_of_export():
    def render_failure():
        from app.results import show_results

        show_results(
            {
                "completion_status": "failed",
                "final_answer": "Research failed",
                "errors": [{"agent": "web", "message": "Failed to retrieve results."}],
            }
        )

    at = AppTest.from_function(render_failure, default_timeout=15).run()
    assert not at.exception
    assert any("Research failed" in error.value for error in at.error)
    assert not at.get("download_button")


def test_clarification_is_immediately_visible_and_can_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "paused.sqlite"))
    app_path = Path(__file__).resolve().parent.parent / "app" / "main.py"
    at = AppTest.from_file(str(app_path), default_timeout=25).run()
    at.selectbox(key="research_mode").select("Files only").run()
    at.checkbox(key="enable_hitl").check().run()
    at.chat_input(key="research_question").set_value("RAG").run()
    assert not at.exception
    assert at.session_state["pending_interrupt"]
    assert at.chat_input(key="research_question").disabled
    at.text_input(key="hitl_clarification_input").set_value("Compare retrieval methods")
    at.button(key="resume_research").click().run()
    assert not at.exception
    assert at.session_state["pending_interrupt"] is None
    assert "Compare retrieval methods" in at.session_state["last_research_state"]["user_query"]


def test_dataset_answer_is_visible_once_and_report_is_on_demand(tmp_path, monkeypatch):
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "dataset.sqlite"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    at = AppTest.from_file("../app/main.py", default_timeout=25).run()
    at.selectbox(key="research_mode").select("Files only").run()
    at.file_uploader[0].upload("latency.csv", b"latency\n10\n20\n30\n", "text/csv").run()
    at.chat_input(key="research_question").set_value("What is the mean latency?").run()
    assert not at.exception
    assert [(m.label, m.value) for m in at.metric] == [("Mean latency", "20.0")]
    assert any("latency.csv" in c.value and "3 rows" in c.value for c in at.caption)
    assert len(at.warning) == 1
    assert not any(
        "Verified findings" in m.value or "LLM unavailable" in m.value for m in at.markdown
    )
    assert len(at.get("download_button")) == 3

    at.session_state["result_view"] = "Report"
    at.run()
    assert not at.exception
    reports = [m.value for m in at.markdown if "Verified findings" in m.value]
    assert len(reports) == 1
    assert "LLM unavailable" not in reports[0]
    assert len(at.warning) == 1
    assert "Degraded execution" in at.session_state["last_research_state"]["final_answer"]
    assert "What is the mean latency?" not in reports[0]
    assert str(tmp_path) not in reports[0]

    at.session_state["result_view"] = "Run details"
    at.run()
    assert not at.exception
    assert any("LLM unavailable" in m.value for m in at.markdown)
    at.chat_input(key="research_question").set_value("What is the max latency?").run()
    assert not at.exception
    assert [m.value for m in at.metric] == ["30.0"]
    assert any(e.label == "Earlier questions" for e in at.expander)
    at.button(key="new_research").click().run()
    assert not at.exception
    assert not at.metric and not at.tabs
    assert at.session_state["uploaded_docs_meta"] == []


def test_report_downloads_are_built_on_demand():
    from app.results import _download

    report = "# Report\n\nNo verified findings."
    assert _download(report, "md") == report.encode()
    assert _download(report, "pdf").startswith(b"%PDF")
    assert _download(report, "docx").startswith(b"PK")


def test_same_named_uploads_do_not_overwrite_one_another(tmp_path):
    first = save_uploaded_bytes("sample.csv", b"x\n1", upload_dir=tmp_path)
    second = save_uploaded_bytes("sample.csv", b"x\n2", upload_dir=tmp_path)
    assert Path(first["file_path"]).read_bytes() == b"x\n1"
    assert Path(second["file_path"]).read_bytes() == b"x\n2"


def test_data_page_uses_one_upload_for_multiple_calculations(tmp_path, monkeypatch):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    at = AppTest.from_string(
        "from app.views import render_data_analysis\nrender_data_analysis()",
        default_timeout=25,
    ).run()
    at.file_uploader[0].upload("scores.csv", b"score\n1\n3\n", "text/csv").run()
    assert not at.exception and not at.error
    assert [m.value for m in at.metric] == ["2", "1", "0"]
    at.text_area[0].set_value("result = df['score'].mean()")
    at.button[0].click().run()
    assert not at.exception and not at.error
    at.text_area[0].set_value("result = df.to_csv('blocked.csv')")
    at.button[0].click().run()
    assert not at.exception and "Blocked" in at.error[0].value
    assert len(list(tmp_path.rglob("scores.csv"))) == 1
