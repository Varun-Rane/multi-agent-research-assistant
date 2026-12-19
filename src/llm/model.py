"""Provider-agnostic LLM factory supporting Groq (primary) and Hugging Face (fallback)."""

from __future__ import annotations

from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.utils.logging_config import get_logger

logger = get_logger("llm.model")

ProviderName = Literal["groq", "huggingface"]
ModelTier = Literal["primary", "fast"]


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider cannot be initialized due to missing config."""


class LLMSettings(BaseSettings):
    """Environment-backed LLM configuration.

    Reads values from ``.env`` and process environment variables without ever
    hardcoding credentials.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: ProviderName = Field(default="groq", alias="LLM_PROVIDER")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=2048, ge=128, le=32768, alias="LLM_MAX_TOKENS")
    request_timeout_seconds: int = Field(
        default=30, ge=5, le=300, alias="REQUEST_TIMEOUT_SECONDS"
    )

    groq_api_key: SecretStr | None = Field(default=None, alias="GROQ_API_KEY")
    groq_model_primary: str = Field(
        default="llama-3.3-70b-versatile", alias="GROQ_MODEL_PRIMARY"
    )
    groq_model_fast: str = Field(
        default="llama-3.1-8b-instant", alias="GROQ_MODEL_FAST"
    )

    huggingfacehub_api_token: SecretStr | None = Field(
        default=None, alias="HUGGINGFACEHUB_API_TOKEN"
    )
    hf_model_id: str = Field(
        default="Qwen/Qwen2.5-7B-Instruct", alias="HF_MODEL_ID"
    )


def _is_placeholder_secret(secret: SecretStr | None) -> bool:
    """Return True if a secret is missing, blank, or an unedited template value."""
    if secret is None:
        return True
    raw = secret.get_secret_value().strip()
    if not raw:
        return True
    return raw.startswith("your_") and raw.endswith("_here")


def _build_groq_chat_model(
    settings: LLMSettings,
    *,
    tier: ModelTier,
    temperature: float,
    max_tokens: int,
) -> BaseChatModel:
    if _is_placeholder_secret(settings.groq_api_key):
        raise LLMProviderError(
            "GROQ_API_KEY is not configured. Copy .env.example to .env and set GROQ_API_KEY."
        )

    from langchain_groq import ChatGroq

    model_name = (
        settings.groq_model_primary if tier == "primary" else settings.groq_model_fast
    )
    logger.debug("Initializing Groq ChatModel '%s' (tier=%s).", model_name, tier)
    return ChatGroq(
        model=model_name,
        api_key=settings.groq_api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=float(settings.request_timeout_seconds),
        max_retries=2,
    )


def _build_huggingface_chat_model(
    settings: LLMSettings,
    *,
    temperature: float,
    max_tokens: int,
) -> BaseChatModel:
    if _is_placeholder_secret(settings.huggingfacehub_api_token):
        raise LLMProviderError(
            "HUGGINGFACEHUB_API_TOKEN is not configured. Set it in .env to use Hugging Face."
        )

    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

    token = settings.huggingfacehub_api_token.get_secret_value()  # type: ignore[union-attr]
    logger.debug("Initializing Hugging Face ChatModel '%s'.", settings.hf_model_id)
    endpoint = HuggingFaceEndpoint(
        repo_id=settings.hf_model_id,
        model=settings.hf_model_id,
        task="text-generation",
        huggingfacehub_api_token=token,
        max_new_tokens=max_tokens,
        temperature=max(temperature, 0.01),
        timeout=settings.request_timeout_seconds,
    )
    return ChatHuggingFace(llm=endpoint)


def get_llm(
    *,
    provider: ProviderName | None = None,
    tier: ModelTier = "primary",
    temperature: float | None = None,
    max_tokens: int | None = None,
    settings: LLMSettings | None = None,
) -> BaseChatModel:
    """Create a configured chat model for the requested provider and tier.

    Args:
        provider: Override active provider (``"groq"`` or ``"huggingface"``).
        tier: ``"primary"`` for complex reasoning or ``"fast"`` for lightweight routing/parsing.
        temperature: Optional temperature override.
        max_tokens: Optional output token cap override.
        settings: Optional pre-loaded :class:`LLMSettings` instance (useful in tests).

    Returns:
        A LangChain ``BaseChatModel`` ready for ``invoke`` or ``with_structured_output``.
    """
    cfg = settings or LLMSettings()
    active_provider = provider or cfg.llm_provider
    resolved_temp = cfg.llm_temperature if temperature is None else temperature
    resolved_tokens = cfg.llm_max_tokens if max_tokens is None else max_tokens

    if active_provider == "groq":
        return _build_groq_chat_model(
            cfg, tier=tier, temperature=resolved_temp, max_tokens=resolved_tokens
        )
    if active_provider == "huggingface":
        return _build_huggingface_chat_model(
            cfg, temperature=resolved_temp, max_tokens=resolved_tokens
        )

    raise LLMProviderError(f"Unsupported LLM provider: {active_provider!r}")


def get_llm_with_fallback(
    *,
    tier: ModelTier = "primary",
    temperature: float | None = None,
    max_tokens: int | None = None,
    settings: LLMSettings | None = None,
) -> Runnable:
    """Return a primary chat model chained with configured fallback providers.

    Fallback order:
    1. Configured primary provider (e.g. Groq primary)
    2. Fast tier of Groq (if primary was Groq primary)
    3. Alternate provider (Hugging Face if Groq is primary, or Groq if HF is primary)
       whenever its API token is configured.
    """
    cfg = settings or LLMSettings()
    primary_model = get_llm(
        provider=cfg.llm_provider,
        tier=tier,
        temperature=temperature,
        max_tokens=max_tokens,
        settings=cfg,
    )

    fallbacks: list[BaseChatModel] = []
    if cfg.llm_provider == "groq" and tier == "primary":
        try:
            fallbacks.append(
                get_llm(
                    provider="groq",
                    tier="fast",
                    temperature=temperature,
                    max_tokens=max_tokens,
                    settings=cfg,
                )
            )
        except LLMProviderError:
            pass

    alternate: ProviderName = "huggingface" if cfg.llm_provider == "groq" else "groq"
    try:
        fallbacks.append(
            get_llm(
                provider=alternate,
                tier=tier,
                temperature=temperature,
                max_tokens=max_tokens,
                settings=cfg,
            )
        )
    except LLMProviderError:
        logger.debug("Alternate fallback provider '%s' not configured; skipping.", alternate)

    if fallbacks:
        return primary_model.with_fallbacks(fallbacks)
    return primary_model
