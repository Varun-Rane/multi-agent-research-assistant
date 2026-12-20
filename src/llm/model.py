"""Provider-agnostic LLM factory supporting Groq (primary) and Hugging Face (fallback)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.llm.prompts import build_agent_prompt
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
    request_timeout_seconds: int = Field(default=30, ge=5, le=300, alias="REQUEST_TIMEOUT_SECONDS")

    groq_api_key: SecretStr | None = Field(default=None, alias="GROQ_API_KEY")
    groq_model_primary: str = Field(default="llama-3.3-70b-versatile", alias="GROQ_MODEL_PRIMARY")
    groq_model_fast: str = Field(default="llama-3.1-8b-instant", alias="GROQ_MODEL_FAST")

    huggingfacehub_api_token: SecretStr | None = Field(
        default=None, alias="HUGGINGFACEHUB_API_TOKEN"
    )
    hf_model_id: str = Field(default="Qwen/Qwen2.5-7B-Instruct", alias="HF_MODEL_ID")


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

    model_name = settings.groq_model_primary if tier == "primary" else settings.groq_model_fast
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
    secret = settings.huggingfacehub_api_token
    if secret is None or _is_placeholder_secret(secret):
        raise LLMProviderError(
            "HUGGINGFACEHUB_API_TOKEN is not configured. Set it in .env to use Hugging Face."
        )

    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

    if "://" in settings.hf_model_id:
        raise LLMProviderError("HF_MODEL_ID must be a Hugging Face repository ID.")
    logger.debug("Initializing Hugging Face ChatModel '%s'.", settings.hf_model_id)
    endpoint = HuggingFaceEndpoint(
        model=settings.hf_model_id,
        task="text-generation",
        huggingfacehub_api_token=secret.get_secret_value(),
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


def _structured_runner(
    model: BaseChatModel, schema: type[BaseModel], provider: ProviderName | None = None
) -> Runnable:
    # ChatHuggingFace's default function-calling mode rejects Pydantic schemas.
    if provider == "huggingface":
        runner = model.with_structured_output(schema, method="json_schema")
    else:
        runner = model.with_structured_output(schema)
    # Validate *inside* the provider chain so a malformed response triggers fallback.
    return runner | RunnableLambda(schema.model_validate)


def _require_text(message: Any) -> Any:
    content = getattr(message, "content", message)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The model returned no usable text.")
    return message


def get_llm_with_fallback(
    *,
    tier: ModelTier = "primary",
    temperature: float | None = None,
    max_tokens: int | None = None,
    settings: LLMSettings | None = None,
    schema: type[BaseModel] | None = None,
    on_fallback: Callable[[str], None] | None = None,
) -> Runnable:
    """Prepare each provider independently before composing compatible runnables."""
    cfg = settings or LLMSettings()
    candidates: list[tuple[ProviderName, ModelTier]] = [(cfg.llm_provider, tier)]
    if cfg.llm_provider == "groq" and tier == "primary":
        candidates.append(("groq", "fast"))
    candidates.append(("huggingface" if cfg.llm_provider == "groq" else "groq", tier))

    runners: list[Runnable] = []
    for index, (provider, model_tier) in enumerate(candidates):
        try:
            model = get_llm(
                provider=provider,
                tier=model_tier,
                temperature=temperature,
                max_tokens=max_tokens,
                settings=cfg,
            )
            runner = (
                _structured_runner(model, schema, provider)
                if schema
                else model | RunnableLambda(_require_text)
            )
            if index and on_fallback:
                label = f"{provider} ({model_tier})"
                runner = runner.with_listeners(on_start=lambda run, name=label: on_fallback(name))
            runners.append(runner)
        except Exception as exc:
            # Provider errors may contain credentials or request payloads.
            logger.debug("Skipping %s (%s): %s", provider, model_tier, type(exc).__name__)

    if not runners:
        raise LLMProviderError("No compatible LLM provider is available.")
    return runners[0].with_fallbacks(runners[1:]) if len(runners) > 1 else runners[0]


def invoke_agent_llm(
    agent: str,
    template: str,
    inputs: dict[str, Any],
    *,
    tier: ModelTier,
    temperature: float,
    fallback: str,
    schema: type[BaseModel] | None = None,
    llm: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Return an agent response and a safe execution record for the graph and UI."""
    event = {"agent": agent, "status": "completed"}

    def record_fallback(provider: str) -> None:
        event.update(status="degraded", reason=f"Used the fallback model {provider}.")

    try:
        if llm is None:
            runner = get_llm_with_fallback(
                tier=tier, temperature=temperature, schema=schema, on_fallback=record_fallback
            )
        else:
            runner = _structured_runner(llm, schema) if schema else llm
        prompt = build_agent_prompt(agent, template)
        response = (prompt | runner).invoke(inputs)
        if schema is None:
            _require_text(response)
            response = getattr(response, "content", response).strip()
        return response, event
    except Exception as exc:
        kind = type(exc).__name__
        logger.warning("%s LLM unavailable (%s). %s", agent, kind, fallback)
        event.update(status="degraded", error_type=kind, reason=f"LLM unavailable. {fallback}")
        return None, event
