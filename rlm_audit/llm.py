"""Thin provider-agnostic LLM caller wrapper.

Reads provider, API key, and default model from environment variables.
Supports Groq, OpenAI, and Gemini APIs.
"""

from __future__ import annotations

import os
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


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


DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_FALLBACK_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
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


def _call_groq(model: str, messages: list[dict[str, str]], api_key: str) -> str:
    from openai import OpenAI, NotFoundError, BadRequestError

    global _RESOLVED_GROQ_MODEL

    base_url = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    client = OpenAI(api_key=api_key, base_url=base_url)

    # If we already found a working model in a previous turn and no explicit model was requested, reuse it
    if _RESOLVED_GROQ_MODEL and model == DEFAULT_GROQ_MODEL:
        model = _RESOLVED_GROQ_MODEL

    # Discover live models from Groq account
    live_models = _get_available_groq_models(client)

    # Build prioritized candidate list
    candidates: list[str] = []
    if model:
        candidates.append(model)

    # Add known fallbacks that exist in live_models or general fallbacks
    for m in GROQ_FALLBACK_MODELS:
        if m not in candidates:
            candidates.append(m)

    # Add any other live chat models discovered from account
    for m in live_models:
        if m not in candidates:
            candidates.append(m)

    last_err: Exception | None = None

    for candidate in candidates:
        try:
            response = client.chat.completions.create(
                model=candidate,
                messages=messages,  # type: ignore[arg-type]
            )
            _RESOLVED_GROQ_MODEL = candidate
            return response.choices[0].message.content or ""
        except (NotFoundError, BadRequestError) as err:
            err_str = str(err).lower()
            # If model is decommissioned, not found, or not accessible, proceed to next candidate
            if any(k in err_str for k in ["model", "decommissioned", "not found", "access", "invalid_request_error"]):
                last_err = err
                print(f"[Notice] Groq model '{candidate}' unavailable ({err.message if hasattr(err, 'message') else 'unsupported'}), trying next available model...")
                continue
            raise

    if last_err:
        raise last_err
    return ""


def _call_openai(model: str, messages: list[dict[str, str]], api_key: str) -> str:
    from openai import OpenAI

    base_url = os.environ.get("OPENAI_BASE_URL")
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore[arg-type]
    )
    return response.choices[0].message.content or ""


def _call_gemini(model: str, messages: list[dict[str, str]], api_key: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)

    # Separate system prompt if present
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
    return response.text or ""


def call(model: str | None, messages: list[dict[str, str]]) -> str:
    """Make an LLM call using the configured provider.

    Args:
        model: Model name/identifier (e.g. 'llama-3.3-70b-versatile', 'gpt-4o', 'gemini-2.5-flash').
               If empty or None, falls back to environment defaults.
        messages: List of message dictionaries with 'role' and 'content'.

    Returns:
        The text response generated by the model.
    """
    # Optional test mock support
    mock_response = os.environ.get("RLM_MOCK_RESPONSE")
    if mock_response is not None:
        return mock_response

    provider = get_provider()

    if provider == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY environment variable is not set. "
                "Please export GROQ_API_KEY=<your-key>."
            )
        target_model = model or os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        return _call_groq(target_model, messages, api_key)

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
