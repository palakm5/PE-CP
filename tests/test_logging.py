"""Tests for Phase A observability, logging schema, API key redaction, and failover controls."""

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import MagicMock, patch
import pytest

from rlm_audit.llm import LLMResponse, call
from rlm_audit.logging_utils import AuditLogger, redact_api_keys
from rlm_audit.loop import run_rlm
from rlm_audit.pricing import estimate_cost


def test_pricing_estimation():
    # llama-3.3-70b-versatile: $0.59 / $0.79 per million
    cost = estimate_cost("llama-3.3-70b-versatile", tokens_in=100_000, tokens_out=50_000)
    # (100k * 0.59 + 50k * 0.79) / 1M = 0.059 + 0.0395 = 0.0985
    assert abs(cost - 0.0985) < 1e-5


def test_log_step_and_summary_schema(tmp_path: Path):
    logger = AuditLogger(log_dir=tmp_path, run_id="test_run_123")

    step_record = logger.log_step(
        iteration=1,
        model_requested="llama-3.3-70b-versatile",
        model_served="llama-3.3-70b-versatile",
        latency_ms=150.5,
        tokens_in=500,
        tokens_out=120,
        code_extracted=True,
        exec_status="ok",
        output_truncated=False,
        error_message=None,
        role="root",
        parent_call_id=None,
        extracted_code="print('hello')",
        stdout="hello\n",
        stderr="",
        exit_code=0,
        is_final=False,
    )

    # Validate required schema fields on model call record
    for field in [
        "run_id",
        "call_id",
        "parent_call_id",
        "iteration",
        "timestamp",
        "role",
        "model_requested",
        "model_served",
        "latency_ms",
        "tokens_in",
        "tokens_out",
        "estimated_cost",
        "code_extracted",
        "exec_status",
        "output_truncated",
        "error_message",
    ]:
        assert field in step_record, f"Missing required field: {field}"

    assert step_record["run_id"] == "test_run_123"
    assert step_record["parent_call_id"] is None
    assert step_record["role"] == "root"
    assert step_record["code_extracted"] is True
    assert step_record["exec_status"] == "ok"
    assert step_record["output_truncated"] is False

    summary_record = logger.log_summary(
        final_status="final_called",
        findings_count=2,
        total_iterations=1,
    )

    assert summary_record["record_type"] == "run_summary"
    assert summary_record["final_status"] == "final_called"
    assert summary_record["findings_count"] == 2
    assert summary_record["total_tokens"] == 620
    assert summary_record["estimated_cost"] > 0


def test_api_keys_never_appear_in_logs(tmp_path: Path, monkeypatch):
    dummy_groq_key = "gsk_secretgroqtoken1234567890abcdef"
    dummy_openai_key = "sk-livemockopenaikey9876543210zyxw"
    monkeypatch.setenv("GROQ_API_KEY", dummy_groq_key)
    monkeypatch.setenv("OPENAI_API_KEY", dummy_openai_key)

    logger = AuditLogger(log_dir=tmp_path, run_id="security_run")

    # Attempt to log raw keys in response, code, stdout, stderr, error message
    logger.log_step(
        iteration=1,
        model_requested="llama-3.3-70b-versatile",
        model_served="llama-3.3-70b-versatile",
        latency_ms=100.0,
        tokens_in=10,
        tokens_out=10,
        code_extracted=True,
        exec_status="error",
        output_truncated=False,
        error_message=f"Leak error with {dummy_groq_key}",
        extracted_code=f"apiKey = '{dummy_openai_key}'",
        stdout=f"Output with key {dummy_groq_key}",
        stderr=f"Error with key {dummy_openai_key}",
    )

    log_content = logger.log_path.read_text(encoding="utf-8")
    assert dummy_groq_key not in log_content
    assert dummy_openai_key not in log_content
    assert "[REDACTED_API_KEY]" in log_content


def test_no_failover_flag_and_env(monkeypatch):
    from openai import BadRequestError

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_testkey")

    mock_client = MagicMock()
    err_resp = MagicMock(status_code=400)
    mock_client.chat.completions.create.side_effect = BadRequestError(
        message="Model decommissioned",
        response=err_resp,
        body={"error": {"code": "model_decommissioned"}},
    )

    # 1. With no_failover=True, should raise immediately without fallback
    with patch("openai.OpenAI", return_value=mock_client):
        with pytest.raises(BadRequestError):
            call(model="llama-old", messages=[{"role": "user", "content": "hi"}], no_failover=True)
        assert mock_client.chat.completions.create.call_count == 1

    # 2. With NO_FAILOVER=1 environment variable
    mock_client.reset_mock()
    monkeypatch.setenv("NO_FAILOVER", "1")
    with patch("openai.OpenAI", return_value=mock_client):
        with pytest.raises(BadRequestError):
            call(model="llama-old", messages=[{"role": "user", "content": "hi"}])
        assert mock_client.chat.completions.create.call_count == 1


def test_cli_report_subcommand(tmp_path: Path):
    logger = AuditLogger(log_dir=tmp_path, run_id="report_test")
    logger.log_step(
        iteration=1,
        model_requested="llama-3.3-70b-versatile",
        model_served="llama-3.3-70b-versatile",
        latency_ms=200.0,
        tokens_in=300,
        tokens_out=150,
        code_extracted=True,
        exec_status="ok",
        output_truncated=False,
        error_message=None,
        is_final=True,
        final_findings=[{
            "file": "auth.py",
            "line": 7,
            "category": "security",
            "severity": "high",
            "evidence": "SECRET_API_KEY",
        }],
    )
    logger.log_summary(
        final_status="final_called",
        findings_count=1,
        total_iterations=1,
    )

    proc = subprocess.run(
        [sys.executable, "cli.py", "report", str(logger.log_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "AUDIT RUN REPORT: report_test" in proc.stdout
    assert "FINAL_CALLED" in proc.stdout
    assert "Tokens (In / Out):" in proc.stdout
    assert "Estimated Cost:" in proc.stdout
    assert "auth.py:7" in proc.stdout
