"""Unit tests for Phase C sub-calls, budget enforcement, and parent/child log linking."""

import json
from pathlib import Path
from unittest.mock import patch
import pytest

from rlm_audit.env import set_repo_root, sub_query
from rlm_audit.llm import LLMResponse
from rlm_audit.sandbox import run_code


@pytest.fixture
def dummy_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "sample.py").write_text("def insecure():\n    return 'secret'\n")
    return repo


def test_sub_query_success(dummy_repo: Path, tmp_path: Path, monkeypatch):
    set_repo_root(dummy_repo)
    state_file = tmp_path / "budget.json"
    log_file = tmp_path / "run.jsonl"
    monkeypatch.setenv("RLM_BUDGET_STATE_FILE", str(state_file))
    monkeypatch.setenv("RLM_LOG_PATH", str(log_file))
    monkeypatch.setenv("RLM_RUN_ID", "test_run_sub")
    monkeypatch.setenv("RLM_PARENT_CALL_ID", "call_root_1")
    monkeypatch.setenv("RLM_ITERATION", "1")

    mock_resp = LLMResponse(
        content="Found insecure secret return",
        model_requested="llama-3.1-8b-instant",
        model_served="llama-3.1-8b-instant",
        latency_ms=80.0,
        tokens_in=50,
        tokens_out=20,
        failovers=[],
    )

    with patch("rlm_audit.llm.call", return_value=mock_resp):
        ans = sub_query("Check this code for secrets", "def insecure(): return 'secret'")
        assert ans == "Found insecure secret return"

    # Verify log record created and linked to parent
    assert log_file.exists()
    lines = [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
    assert len(lines) == 1
    record = lines[0]
    assert record["record_type"] == "sub_call"
    assert record["role"] == "sub"
    assert record["parent_call_id"] == "call_root_1"
    assert record["tokens_in"] == 50
    assert record["tokens_out"] == 20


def test_sub_query_max_input_chars_exceeded(dummy_repo: Path, tmp_path: Path, monkeypatch):
    set_repo_root(dummy_repo)
    monkeypatch.setenv("MAX_SUB_QUERY_CHARS", "20")
    monkeypatch.setenv("RLM_BUDGET_STATE_FILE", str(tmp_path / "b.json"))

    with pytest.raises(ValueError, match="exceeds maximum length of 20 characters"):
        sub_query("instruction", "This input string is way too long for the budget")


def test_sub_query_max_calls_budget(dummy_repo: Path, tmp_path: Path, monkeypatch):
    set_repo_root(dummy_repo)
    state_file = tmp_path / "budget.json"
    monkeypatch.setenv("RLM_BUDGET_STATE_FILE", str(state_file))
    monkeypatch.setenv("MAX_SUB_CALLS", "2")

    mock_resp = LLMResponse(
        content="ok",
        model_requested="llama-3.1-8b-instant",
        model_served="llama-3.1-8b-instant",
        latency_ms=20.0,
        tokens_in=10,
        tokens_out=5,
        failovers=[],
    )

    with patch("rlm_audit.llm.call", return_value=mock_resp):
        # Call 1: OK
        sub_query("test 1", "data 1")
        # Call 2: OK
        sub_query("test 2", "data 2")
        # Call 3: Exceeds budget
        with pytest.raises(RuntimeError, match="maximum sub_query calls"):
            sub_query("test 3", "data 3")


def test_sub_query_total_token_budget(dummy_repo: Path, tmp_path: Path, monkeypatch):
    set_repo_root(dummy_repo)
    state_file = tmp_path / "budget.json"
    monkeypatch.setenv("RLM_BUDGET_STATE_FILE", str(state_file))
    monkeypatch.setenv("TOTAL_TOKEN_BUDGET", "100")

    mock_resp = LLMResponse(
        content="ok",
        model_requested="llama-3.1-8b-instant",
        model_served="llama-3.1-8b-instant",
        latency_ms=20.0,
        tokens_in=60,
        tokens_out=50,  # 110 tokens total, exceeds 100 on next check
        failovers=[],
    )

    with patch("rlm_audit.llm.call", return_value=mock_resp):
        # Call 1 consumes 110 tokens
        sub_query("test 1", "data 1")
        # Call 2 should be rejected due to cumulative tokens >= 100
        with pytest.raises(RuntimeError, match="total token budget"):
            sub_query("test 2", "data 2")


def test_sandbox_subquery_and_parent_call_linking(dummy_repo: Path, tmp_path: Path, monkeypatch):
    log_file = tmp_path / "audit_run.jsonl"
    budget_file = tmp_path / "budget_state.json"

    # Use RLM_MOCK_RESPONSE so the isolated subprocess uses mock LLM response
    monkeypatch.setenv("RLM_MOCK_RESPONSE", "Identified function returning secret")

    # Model snippet calls sub_query directly in REPL
    code = (
        "content = read_file('sample.py')\n"
        "res = sub_query('Summarize', content)\n"
        "print('Sub-result:', res)\n"
    )

    result = run_code(
        code=code,
        repo_path=dummy_repo,
        parent_call_id="call_root_turn_1",
        run_id="run_sandbox_test",
        iteration=1,
        log_path=log_file,
        budget_state_file=budget_file,
    )

    assert result.exit_code == 0
    assert "Sub-result: Identified function returning secret" in result.stdout

    # Verify log entry links parent_call_id
    assert log_file.exists()
    records = [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
    assert len(records) == 1
    assert records[0]["role"] == "sub"
    assert records[0]["parent_call_id"] == "call_root_turn_1"
