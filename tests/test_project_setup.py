"""Smoke tests for Milestone 1 project foundation."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_required_directories_exist() -> None:
    expected_dirs = [
        "app",
        "app/components",
        "src/agents",
        "src/graph",
        "src/tools",
        "src/rag",
        "src/llm",
        "src/memory",
        "src/evaluation",
        "src/utils",
        "tests",
        "data",
        "docs",
    ]
    for rel_dir in expected_dirs:
        assert (PROJECT_ROOT / rel_dir).is_dir(), f"Missing directory: {rel_dir}"


def test_required_foundation_files_exist() -> None:
    expected_files = [
        "README.md",
        "pyproject.toml",
        "requirements.txt",
        "uv.lock",
        ".env.example",
        ".gitignore",
        "docs/architecture.md",
        "docs/workflow.md",
        "docs/agent_responsibilities.md",
        "app/main.py",
    ]
    for rel_file in expected_files:
        assert (PROJECT_ROOT / rel_file).is_file(), f"Missing file: {rel_file}"
