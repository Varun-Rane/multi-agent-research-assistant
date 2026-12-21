"""Unit tests for the provider-agnostic LLM factory and prompt registry."""

from __future__ import annotations

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from src import llm
from src.agents.planning import StructuredQuerySchema, understand_query
from src.llm import (
    LLMProviderError,
    LLMSettings,
    ask_with_fallback,
    bind_schema,
    get_llm,
)
from src.prompts import PROMPT_REGISTRY, build_agent_prompt
from src.state import create_initial_state


def test_get_llm_raises_without_groq_key() -> None:
    settings = LLMSettings(_env_file=None, GROQ_API_KEY=None)
    with pytest.raises(LLMProviderError, match="GROQ_API_KEY"):
        get_llm(provider="groq", settings=settings)


def test_get_llm_rejects_placeholder_secret() -> None:
    settings = LLMSettings(
        _env_file=None,
        GROQ_API_KEY=SecretStr("your_groq_api_key_here"),
    )
    with pytest.raises(LLMProviderError, match="GROQ_API_KEY"):
        get_llm(provider="groq", settings=settings)


def test_get_llm_raises_without_huggingface_token() -> None:
    settings = LLMSettings(_env_file=None, HUGGINGFACEHUB_API_TOKEN=None)
    with pytest.raises(LLMProviderError, match="HUGGINGFACEHUB_API_TOKEN"):
        get_llm(provider="huggingface", settings=settings)


def test_get_llm_builds_groq_model_with_tiers() -> None:
    settings = LLMSettings(
        _env_file=None,
        GROQ_API_KEY=SecretStr("offline-test"),
        GROQ_MODEL_PRIMARY="test-primary",
        GROQ_MODEL_FAST="test-fast",
        LLM_TEMPERATURE=0.2,
        LLM_MAX_TOKENS=1024,
    )
    primary = get_llm(provider="groq", tier="primary", settings=settings)
    fast = get_llm(provider="groq", tier="fast", settings=settings)

    assert getattr(primary, "model_name", None) == "test-primary"
    assert getattr(fast, "model_name", None) == "test-fast"


def test_invalid_text_tries_fast_groq_before_huggingface(monkeypatch):
    calls = []

    def get_model(provider, tier, **kwargs):
        calls.append((provider, tier))
        return RunnableLambda(lambda _: " " if tier == "primary" else "fast answer")

    monkeypatch.setattr(llm, "get_llm", get_model)
    prompt = build_agent_prompt("report", "{question}")
    answer, alternate = ask_with_fallback(prompt, {"question": "Research"}, "primary", 0.1)
    assert answer == "fast answer"
    assert alternate == "groq (fast)"
    assert calls == [("groq", "primary"), ("groq", "fast")]


def test_build_agent_prompt_valid_and_invalid_keys() -> None:
    assert "verification" in PROMPT_REGISTRY
    prompt = build_agent_prompt("verification", "Verify: {claims}")
    formatted = prompt.format_messages(claims="Test claim")
    assert len(formatted) == 2
    assert "mathematical proof" in formatted[0].content

    with pytest.raises(KeyError):
        build_agent_prompt("nonexistent_agent", "{input}")


def test_huggingface_structured_runner_can_be_built_offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    settings = LLMSettings(
        _env_file=None, LLM_PROVIDER="huggingface", HUGGINGFACEHUB_API_TOKEN="offline-test"
    )
    runner = bind_schema(get_llm(settings=settings), StructuredQuerySchema, "huggingface")
    assert runner is not None


@pytest.mark.parametrize("failure", ["init", "binding", "invoke", "validation"])
def test_structured_agent_recovers_on_alternate_provider(monkeypatch, failure):
    calls = []

    class Chat:
        def __init__(self, provider):
            self.provider = provider

        def with_structured_output(self, schema, **kwargs):
            assert schema is StructuredQuerySchema
            if self.provider == "groq" and failure == "binding":
                raise NotImplementedError
            if self.provider == "huggingface":
                assert kwargs == {"method": "json_schema"}

            def reply(_prompt):
                calls.append(self.provider)
                if self.provider == "groq":
                    if failure == "invoke":
                        raise TimeoutError
                    return {"intent": "invalid"}
                return {"domain": "from alternate"}

            return RunnableLambda(reply)

    def get_model(provider, **_kwargs):
        if failure == "init" and provider == "groq":
            raise LLMProviderError("Unavailable")
        return Chat(provider)

    monkeypatch.setattr(llm, "get_llm", get_model)
    result = understand_query(create_initial_state("Compare algorithms"))
    assert result["structured_query"]["domain"] == "from alternate"
    assert calls[-1] == "huggingface"
    assert "huggingface" in result["agent_execution_results"][0]["reason"]


def test_structured_primary_survives_incompatible_fallback(monkeypatch):
    class Chat:
        def with_structured_output(self, schema):
            return RunnableLambda(lambda _: schema(domain="primary works"))

    calls = []

    def get_model(provider, **kwargs):
        calls.append(provider)
        return Chat() if provider == "groq" else object()

    monkeypatch.setattr(llm, "get_llm", get_model)
    result = understand_query(create_initial_state("Compare algorithms"))
    assert result["structured_query"]["domain"] == "primary works"
    assert calls == ["groq"]
    assert result["agent_execution_results"][0]["status"] == "completed"


def test_no_compatible_models_fails_explicitly(monkeypatch):
    monkeypatch.setattr(llm, "get_llm", lambda **_: object())
    with pytest.raises(LLMProviderError):
        prompt = build_agent_prompt("query_understanding", "{question}")
        ask_with_fallback(prompt, {"question": "Research"}, "fast", 0.0, StructuredQuerySchema)


def test_model_not_found_explains_which_settings_to_check(monkeypatch):
    class UnknownModel(Exception):
        code = "model_not_found"

    def missing(**kwargs):
        raise UnknownModel("private details")

    monkeypatch.setattr(llm, "get_llm", missing)
    result = understand_query(create_initial_state("Compare algorithms"))
    event = result["agent_execution_results"][0]
    assert event["status"] == "degraded"
    assert "GROQ_MODEL_FAST" in event["reason"]
    assert "private details" not in str(result)
