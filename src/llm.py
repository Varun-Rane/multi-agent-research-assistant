"""Provider-agnostic LLM factory supporting Groq (primary) and Hugging Face (fallback)."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from time import sleep
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.prompts import build_agent_prompt

logger = logging.getLogger(__name__)

ProviderName = Literal["groq", "huggingface"]
ModelTier = Literal["primary", "fast"]


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider cannot be initialized due to missing config."""


class ModelUnavailableError(LLMProviderError):
    """Groq did not recognize a configured model for this account."""


class LLMSettings(BaseSettings):
    """Read .env and environment variables without exposing secrets in logs."""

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
    groq_model_primary: str = Field(default="openai/gpt-oss-120b", alias="GROQ_MODEL_PRIMARY")
    groq_model_fast: str = Field(default="openai/gpt-oss-20b", alias="GROQ_MODEL_FAST")

    huggingfacehub_api_token: SecretStr | None = Field(
        default=None, alias="HUGGINGFACEHUB_API_TOKEN"
    )
    hf_model_id: str = Field(default="Qwen/Qwen2.5-7B-Instruct", alias="HF_MODEL_ID")


_session = ContextVar("research_session_settings", default=None)


def current_settings():
    return _session.get() or LLMSettings()


@contextmanager
def session_settings(settings):
    """LangGraph propagates the calling context to workers. Never checkpoint secrets."""
    token = _session.set(settings)
    try:
        yield
    finally:
        _session.reset(token)


def _is_placeholder_secret(secret: SecretStr | None) -> bool:
    """Return True if a secret is missing, blank, or an unedited template value."""
    if secret is None:
        return True
    raw = secret.get_secret_value().strip()
    if not raw:
        return True
    return raw.startswith("your_") and raw.endswith("_here")


def get_llm(
    *,
    provider: ProviderName | None = None,
    tier: ModelTier = "primary",
    temperature: float | None = None,
    max_tokens: int | None = None,
    settings: LLMSettings | None = None,
) -> BaseChatModel:
    """Create a chat model only when the selected provider has a key."""
    cfg = settings or current_settings()
    provider = provider or cfg.llm_provider
    if temperature is None:
        temperature = cfg.llm_temperature
    if max_tokens is None:
        max_tokens = cfg.llm_max_tokens

    if provider == "groq":
        if _is_placeholder_secret(cfg.groq_api_key):
            raise LLMProviderError("Set GROQ_API_KEY in .env to use Groq.")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=cfg.groq_model_primary if tier == "primary" else cfg.groq_model_fast,
            api_key=cfg.groq_api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=cfg.request_timeout_seconds,
            max_retries=0,
        )

    if provider != "huggingface":
        raise LLMProviderError(f"Unknown provider {provider!r}")
    token = cfg.huggingfacehub_api_token
    if token is None or _is_placeholder_secret(token):
        raise LLMProviderError("Set HUGGINGFACEHUB_API_TOKEN in .env to use Hugging Face.")
    if "://" in cfg.hf_model_id:
        raise LLMProviderError("HF_MODEL_ID must be a Hugging Face repository ID.")
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

    endpoint = HuggingFaceEndpoint(
        model=cfg.hf_model_id,
        task="text-generation",
        huggingfacehub_api_token=token.get_secret_value(),
        max_new_tokens=max_tokens,
        temperature=max(temperature, 0.01),
        timeout=cfg.request_timeout_seconds,
    )
    return ChatHuggingFace(llm=endpoint)


def bind_schema(model, schema, provider):
    """Each provider needs its own structured output configuration."""
    if provider == "huggingface":
        return model.with_structured_output(schema, method="json_schema")
    return model.with_structured_output(schema)


def ask_model(model, prompt, inputs, schema=None, provider=None):
    """Run one LangChain prompt and validate its answer before accepting it."""
    if schema:
        model = bind_schema(model, schema, provider)
    response = (prompt | model).invoke(inputs)
    if schema:
        return schema.model_validate(response)

    text = getattr(response, "content", response)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The model returned no usable text.")
    return text.strip()


def _invoke_json_mode(model, prompt, inputs, schema):
    """Run Groq JSON mode with explicit schema instructions and local Pydantic validation."""
    messages = prompt.invoke(inputs).to_messages()
    messages.append(
        (
            "human",
            "Return only JSON matching this schema. "
            + json.dumps(schema.model_json_schema(), ensure_ascii=False),
        )
    )
    runner = model.with_structured_output(schema, method="json_mode")
    return schema.model_validate(runner.invoke(messages))


def provider_request(model, prompt, inputs, schema, provider):
    """Retry one short rate limit or switch a rejected Groq tool schema to plain JSON."""
    if provider == "groq" and schema and schema.__name__ == "Article":
        return _invoke_json_mode(model, prompt, inputs, schema), ""
    try:
        return ask_model(model, prompt, inputs, schema, provider), ""
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        if status == 429:
            headers = getattr(getattr(exc, "response", None), "headers", {})
            try:
                wait = float(headers.get("retry-after", 1))
            except (TypeError, ValueError):
                raise
            if not 0 <= wait <= 5:
                raise
            sleep(max(0.5, wait))
            return ask_model(model, prompt, inputs, schema, provider), "HTTP 429, retried once"
        body = getattr(exc, "body", None) or {}
        err_body = body.get("error", {}) if isinstance(body, dict) else {}
        code = getattr(exc, "code", None)
        param = getattr(exc, "param", None)
        if isinstance(body, dict):
            code = code or body.get("code") or err_body.get("code")
            param = param or body.get("param") or err_body.get("param")
        if not (
            status == 400
            and schema
            and provider == "groq"
            and (
                code in {"tool_use_failed", "invalid_json_schema", "json_validate_failed"}
                or param in {"tools", "response_format", "tool_choice"}
            )
        ):
            raise
        result = _invoke_json_mode(model, prompt, inputs, schema)
        return result, "HTTP 400, switched to JSON mode"


def ask_with_fallback(prompt, inputs, tier: ModelTier, temperature: float, schema=None):
    """Only create the next model if the previous attempt fails."""
    settings = current_settings()
    choices: list[tuple[ProviderName, ModelTier]] = [(settings.llm_provider, tier)]
    if settings.llm_provider == "groq":
        if tier == "primary":
            choices.append(("groq", "fast"))
        choices.append(("huggingface", tier))
    else:
        choices.append(("groq", tier))

    missing_model = False
    blocked = set()
    failures = []
    for index, (provider, model_tier) in enumerate(choices):
        if provider in blocked:
            continue
        try:
            model = get_llm(
                provider=provider, tier=model_tier, temperature=temperature, settings=settings
            )
            answer, notice = provider_request(model, prompt, inputs, schema, provider)
            alternate = f"{provider} ({model_tier})" if index or notice else None
            if notice:
                alternate += " · " + notice
            if failures:
                alternate += " after " + ", ".join(failures)
            return answer, alternate
        except Exception as exc:
            # Never put credentials or request bodies from provider errors in the report.
            if provider == "groq" and getattr(exc, "code", None) == "model_not_found":
                missing_model = True
            status = getattr(exc, "status_code", None)
            if status in {400, 429}:
                failures.append(f"{provider} HTTP {status}")
                blocked.add(provider)
            logger.debug("Skipping %s (%s)", provider, type(exc).__name__)
    if missing_model:
        raise ModelUnavailableError("Check GROQ_MODEL_PRIMARY and GROQ_MODEL_FAST in .env.")
    failure = LLMProviderError("No compatible LLM provider returned an answer.")
    failure.diagnostics = ", ".join(failures)
    raise failure


def invoke_agent_llm(
    agent: str,
    template: str,
    inputs: dict,
    *,
    tier: ModelTier,
    temperature: float,
    fallback: str,
    schema: type[BaseModel] | None = None,
    llm=None,
) -> tuple[Any, dict]:
    """Return both the answer and a visible record of any fallback."""
    event = {"agent": agent, "status": "completed"}
    try:
        prompt = build_agent_prompt(agent, template)
        if llm is not None:
            return ask_model(llm, prompt, inputs, schema), event
        answer, alternate = ask_with_fallback(prompt, inputs, tier, temperature, schema)
        if alternate:
            event.update(status="degraded", reason=f"Used the fallback model {alternate}.")
        return answer, event
    except Exception as exc:
        kind = type(exc).__name__
        logger.warning("%s LLM unavailable (%s). %s", agent, kind, fallback)
        reason = "LLM unavailable."
        if isinstance(exc, LLMProviderError) and getattr(exc, "diagnostics", ""):
            reason += " " + exc.diagnostics + "."
        if isinstance(exc, ModelUnavailableError):
            reason += " Check GROQ_MODEL_PRIMARY and GROQ_MODEL_FAST in .env."
        event.update(status="degraded", error_type=kind, reason=f"{reason} {fallback}")
        return None, event
