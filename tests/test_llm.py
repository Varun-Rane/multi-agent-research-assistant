"""Unit tests for the provider-agnostic LLM factory and prompt registry."""

from __future__ import annotations

import pytest
from langchain_core.runnables import RunnableWithFallbacks
from pydantic import SecretStr

from src.llm.model import (
    LLMProviderError,
    LLMSettings,
    get_llm,
    get_llm_with_fallback,
)
from src.llm.prompts import PROMPT_REGISTRY, build_agent_prompt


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
        GROQ_API_KEY=SecretStr("gsk_test_dummy_key_12345"),
        GROQ_MODEL_PRIMARY="llama-3.3-70b-versatile",
        GROQ_MODEL_FAST="llama-3.1-8b-instant",
        LLM_TEMPERATURE=0.2,
        LLM_MAX_TOKENS=1024,
    )
    primary = get_llm(provider="groq", tier="primary", settings=settings)
    fast = get_llm(provider="groq", tier="fast", settings=settings)

    assert getattr(primary, "model_name", None) == "llama-3.3-70b-versatile"
    assert getattr(fast, "model_name", None) == "llama-3.1-8b-instant"


def test_get_llm_with_fallback_attaches_fast_tier() -> None:
    settings = LLMSettings(
        _env_file=None,
        LLM_PROVIDER="groq",
        GROQ_API_KEY=SecretStr("gsk_test_dummy_key_12345"),
        HUGGINGFACEHUB_API_TOKEN=None,
    )
    chain = get_llm_with_fallback(tier="primary", settings=settings)
    assert isinstance(chain, RunnableWithFallbacks)


def test_build_agent_prompt_valid_and_invalid_keys() -> None:
    assert "verification" in PROMPT_REGISTRY
    prompt = build_agent_prompt("verification", "Verify: {claims}")
    formatted = prompt.format_messages(claims="Test claim")
    assert len(formatted) == 2
    assert "mathematical proof" in formatted[0].content

    with pytest.raises(KeyError):
        build_agent_prompt("nonexistent_agent", "{input}")
