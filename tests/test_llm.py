"""Unit tests for provider-agnostic llm wrapper."""

import os
from unittest.mock import MagicMock, patch
import pytest

from rlm_audit.llm import get_provider, call


def test_get_provider_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test123")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert get_provider() == "groq"


def test_get_provider_openai(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test123")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert get_provider() == "openai"


def test_get_provider_explicit(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert get_provider() == "gemini"


def test_groq_missing_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GROQ_API_KEY environment variable is not set"):
        call(model=None, messages=[{"role": "user", "content": "hi"}])


def test_groq_call_mock(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy")

    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = "```python\nprint('Hello from Groq!')\n```"
    mock_resp.choices = [mock_choice]
    mock_client.chat.completions.create.return_value = mock_resp

    with patch("openai.OpenAI", return_value=mock_client):
        res = call(model="llama-3.3-70b-versatile", messages=[{"role": "user", "content": "test"}])
        assert "Hello from Groq!" in res
        mock_client.chat.completions.create.assert_called_once()


def test_groq_decommissioned_fallback(monkeypatch):
    from openai import BadRequestError

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy")

    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = "```python\nprint('Recovered via fallback!')\n```"
    mock_resp.choices = [mock_choice]

    # First attempt raises 400 decommissioned, second succeeds
    err_resp = MagicMock(status_code=400)
    mock_client.chat.completions.create.side_effect = [
        BadRequestError(
            message="The model `old-model` has been decommissioned",
            response=err_resp,
            body={"error": {"code": "model_decommissioned"}},
        ),
        mock_resp,
    ]

    with patch("openai.OpenAI", return_value=mock_client):
        res = call(model="old-model", messages=[{"role": "user", "content": "test"}])
        assert "Recovered via fallback!" in res
        assert mock_client.chat.completions.create.call_count == 2

