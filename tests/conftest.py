"""Keep the test suite independent of local provider credentials."""

import pytest


@pytest.fixture(autouse=True)
def offline_providers(monkeypatch):
    # Empty process variables take precedence over settings in a developer's .env.
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("HUGGINGFACEHUB_API_TOKEN", "")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
