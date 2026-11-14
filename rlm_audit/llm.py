"""Thin provider-agnostic LLM caller wrapper.

Reads provider, API key, and default model from environment variables.
Supports Groq, OpenAI, and Gemini APIs with rich observability and failover tracking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import time
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


@dataclass
class LLMResponse:
    """Rich LLM execution response with observability metadata."""
    content: str
    model_requested: str
    model_served: str
    latency_ms: float
    tokens_in: int
    tokens_out: int
    failovers: list[dict[str, str]] = field(default_factory=list)

    def __str__(self) -> str:
        return self.content

    def __contains__(self, item: str) -> bool:
        return item in self.content


def get_provider() -> str:
    """Determine the active LLM provider from environment variables."""
    provider = os.environ.get("LLM_PROVIDER")
    if provider:
        return provider.lower()
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    return "groq"


DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
GROQ_FALLBACK_MODELS = [
    "qwen/qwen3.8-27b",
    "allam-2-7b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]

_RESOLVED_GROQ_MODEL: str | None = None


def _get_available_groq_models(client: Any) -> list[str]:
    """Fetch active chat models directly from the user's Groq account."""
    try:
        model_list = client.models.list()
        items = model_list.data if hasattr(model_list, "data") else model_list
        active = []
        for m in items:
            mid = getattr(m, "id", None) or (m["id"] if isinstance(m, dict) else str(m))
            lower = mid.lower()
            if any(term in lower for term in ["whisper", "guard", "embed", "tts", "stt", "moderation", "distilbert"]):
                continue
            active.append(mid)
        return active
    except Exception:
        return []


def _call_groq(
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    no_failover: bool = False,
) -> LLMResponse:
    from openai import OpenAI, NotFoundError, BadRequestError

    global _RESOLVED_GROQ_MODEL

    start_time = time.perf_counter()
    base_url = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    client = OpenAI(api_key=api_key, base_url=base_url)

    requested_model = model
    if _RESOLVED_GROQ_MODEL and model == DEFAULT_GROQ_MODEL and not no_failover:
        model = _RESOLVED_GROQ_MODEL

    candidates: list[str] = [model]
    if not no_failover:
        live_models = _get_available_groq_models(client)
        for m in GROQ_FALLBACK_MODELS:
            if m not in candidates:
                candidates.append(m)
        for m in live_models:
            if m not in candidates:
                candidates.append(m)

    failovers: list[dict[str, str]] = []
    last_err: Exception | None = None

    for idx, candidate in enumerate(candidates):
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=candidate,
                    messages=messages,  # type: ignore[arg-type]
                    max_tokens=800,
                )
                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                content = response.choices[0].message.content or ""

                usage = getattr(response, "usage", None)
                tokens_in = getattr(usage, "prompt_tokens", 0) if usage else 0
                tokens_out = getattr(usage, "completion_tokens", 0) if usage else 0

                # Fallback approximations if provider omits token stats
                if tokens_in == 0:
                    tokens_in = max(1, sum(len(m.get("content", "")) // 4 for m in messages))
                if tokens_out == 0:
                    tokens_out = max(1, len(content) // 4)

                _RESOLVED_GROQ_MODEL = candidate
                return LLMResponse(
                    content=content,
                    model_requested=requested_model,
                    model_served=candidate,
                    latency_ms=latency_ms,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    failovers=failovers,
                )
            except (NotFoundError, BadRequestError) as err:
                if no_failover:
                    raise
                err_str = str(err).lower()
                if any(k in err_str for k in ["model", "decommissioned", "not found", "access", "invalid_request_error"]):
                    last_err = err
                    next_model = candidates[idx + 1] if idx + 1 < len(candidates) else "none"
                    reason = err.message if hasattr(err, "message") else str(err)
                    failovers.append({
                        "from_model": candidate,
                        "to_model": next_model,
                        "reason": reason,
                    })
                    print(f"[Notice] Groq model '{candidate}' unavailable ({reason}), trying next available model '{next_model}'...")
                    break
                raise
            except Exception as err:
                if ("429" in str(err) or "rate_limit" in str(err).lower()) and attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise

    if last_err:
        raise last_err
    raise RuntimeError(f"All model candidates failed for {requested_model}.")


def _call_openai(
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
) -> LLMResponse:
    from openai import OpenAI

    start_time = time.perf_counter()
    base_url = os.environ.get("OPENAI_BASE_URL")
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore[arg-type]
    )
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    content = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)
    tokens_in = getattr(usage, "prompt_tokens", 0) if usage else max(1, sum(len(m.get("content", "")) // 4 for m in messages))
    tokens_out = getattr(usage, "completion_tokens", 0) if usage else max(1, len(content) // 4)

    return LLMResponse(
        content=content,
        model_requested=model,
        model_served=model,
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        failovers=[],
    )


def _call_gemini(
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
) -> LLMResponse:
    from google import genai
    from google.genai import types

    start_time = time.perf_counter()
    client = genai.Client(api_key=api_key)

    system_instruction = None
    contents: list[str] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            system_instruction = content
        elif role == "assistant":
            contents.append(f"Model: {content}")
        else:
            contents.append(f"User: {content}")

    prompt_body = "\n\n".join(contents)
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
    ) if system_instruction else None

    response = client.models.generate_content(
        model=model,
        contents=prompt_body,
        config=config,
    )
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    content = response.text or ""

    usage = getattr(response, "usage_metadata", None)
    tokens_in = getattr(usage, "prompt_token_count", 0) if usage else max(1, len(prompt_body) // 4)
    tokens_out = getattr(usage, "candidates_token_count", 0) if usage else max(1, len(content) // 4)

    return LLMResponse(
        content=content,
        model_requested=model,
        model_served=model,
        latency_ms=latency_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        failovers=[],
    )


def call(
    model: str | None,
    messages: list[dict[str, str]],
    no_failover: bool = False,
) -> LLMResponse:
    """Make an LLM call using the configured provider.

    Args:
        model: Model name/identifier (e.g. 'llama-3.3-70b-versatile', 'gpt-4o', 'gemini-2.5-flash').
               If empty or None, falls back to environment defaults.
        messages: List of message dictionaries with 'role' and 'content'.
        no_failover: When True, disables fallback candidates if the requested model fails.

    Returns:
        LLMResponse dataclass containing content, token metrics, latency, and failovers.
    """
    env_no_failover = os.environ.get("NO_FAILOVER", "").lower() in ("1", "true", "yes")
    effective_no_failover = no_failover or env_no_failover

    # Optional test mock support
    mock_response = os.environ.get("RLM_MOCK_RESPONSE")
    if mock_response is not None:
        target_model = model or "mock-model"
        return LLMResponse(
            content=mock_response,
            model_requested=target_model,
            model_served=target_model,
            latency_ms=10.0,
            tokens_in=max(1, sum(len(m.get("content", "")) // 4 for m in messages)),
            tokens_out=max(1, len(mock_response) // 4),
            failovers=[],
        )

    provider = get_provider()

    if provider == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY environment variable is not set. "
                "Please export GROQ_API_KEY=<your-key>."
            )
        target_model = model or os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        return _call_groq(target_model, messages, api_key, no_failover=effective_no_failover)

    if provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable is not set. "
                "Please export OPENAI_API_KEY=<your-key> or set LLM_PROVIDER."
            )
        target_model = model or os.environ.get("OPENAI_MODEL", "gpt-4o")
        return _call_openai(target_model, messages, api_key)

    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable is not set. "
                "Please export GEMINI_API_KEY=<your-key>."
            )
        target_model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        return _call_gemini(target_model, messages, api_key)

    raise ValueError(f"Unsupported LLM provider: {provider}. Supported: 'groq', 'openai', 'gemini'.")
