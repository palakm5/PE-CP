"""Tests for the dashboard data loader, security, and views."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from dashboard.data_loader import (
    get_repo_snippet,
    load_all_runs,
    load_run_detail,
    safe_escape,
)


def test_safe_escape_html_and_text():
    raw = '<script>alert("xss")</script> & "quotes"'
    escaped = safe_escape(raw)
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped
    assert safe_escape(None) == ""


def test_get_repo_snippet(tmp_path: Path):
    repo = tmp_path / "test_repo"
    repo.mkdir()
    sample_file = repo / "module.py"
    sample_file.write_text(
        "\n".join([f"line_{i} = {i}" for i in range(1, 21)]),
        encoding="utf-8",
    )

    # Test center line 10 with window 3
    snippet, start_l, end_l = get_repo_snippet(repo, "module.py", 10, context_lines=3)
    assert start_l == 7
    assert end_l == 13
    assert "->   10 | line_10 = 10" in snippet
    assert "      7 | line_7 = 7" in snippet

    # Test top boundary (line 1)
    snippet_top, s_top, e_top = get_repo_snippet(repo, "module.py", 1, context_lines=3)
    assert s_top == 1
    assert e_top == 4
    assert "->    1 | line_1 = 1" in snippet_top

    # Test path traversal defense
    snippet_escape, _, _ = get_repo_snippet(repo, "../outside.py", 5)
    assert snippet_escape == ""


def test_load_all_runs_handles_malformed_lines(tmp_path: Path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    malformed_log = log_dir / "corrupt_run.jsonl"

    lines = [
        '{"record_type": "iteration_step", "run_id": "corrupt_run", "iteration": 1, "tokens_in": 100, "tokens_out": 50}',
        'CORRUPT_NOT_JSON_LINE{{{',
        "",
        '{"record_type": "run_summary", "run_id": "corrupt_run", "final_status": "final_called", "total_tokens": 150, "estimated_cost": 0.001}',
    ]
    malformed_log.write_text("\n".join(lines), encoding="utf-8")

    runs = load_all_runs(log_dirs=[log_dir], results_dir=tmp_path / "results")
    assert len(runs) == 1
    run = runs[0]
    assert run["run_id"] == "corrupt_run"
    assert run["status"] == "final_called"
    assert run["tokens"] == 150
    assert run["cost"] == 0.001


def test_load_run_detail_subcalls_and_failovers(tmp_path: Path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    run_log = log_dir / "test_nested_run.jsonl"

    records = [
        {
            "record_type": "iteration_step",
            "run_id": "test_nested_run",
            "call_id": "call_root_1",
            "parent_call_id": None,
            "iteration": 1,
            "role": "root",
            "model_served": "primary-model",
            "extracted_code": "x = sub_query('check', 'code')",
            "failovers": [{"from_model": "old-m", "to_model": "primary-model", "reason": "rate_limit"}],
        },
        {
            "record_type": "iteration_step",
            "run_id": "test_nested_run",
            "call_id": "call_sub_1",
            "parent_call_id": "call_root_1",
            "iteration": 1,
            "role": "sub",
            "model_served": "sub-model",
            "extracted_code": "return 'clean'",
        },
        {
            "record_type": "run_summary",
            "run_id": "test_nested_run",
            "final_status": "final_called",
            "total_tokens": 800,
            "estimated_cost": 0.002,
            "failover_events": [{"from_model": "old-m", "to_model": "primary-model", "reason": "rate_limit"}],
        },
    ]

    with run_log.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    detail = load_run_detail("test_nested_run", log_dirs=[log_dir], results_dir=tmp_path / "results")

    assert len(detail["root_steps"]) == 1
    assert detail["root_steps"][0]["call_id"] == "call_root_1"

    # Verify sub-call nesting under parent
    assert "call_root_1" in detail["sub_calls_by_parent"]
    sub_calls = detail["sub_calls_by_parent"]["call_root_1"]
    assert len(sub_calls) == 1
    assert sub_calls[0]["call_id"] == "call_sub_1"

    # Verify failover capture
    assert len(detail["failovers"]) >= 1
    assert detail["failovers"][0]["from_model"] == "old-m"


def test_api_keys_never_appear_in_dashboard_data(tmp_path: Path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    fake_key = "gsk_supersecretapikey1234567890abcdef"

    run_log = log_dir / "secret_run.jsonl"
    run_log.write_text(
        json.dumps({
            "record_type": "iteration_step",
            "run_id": "secret_run",
            "call_id": "c1",
            "extracted_code": f"api_key = '{fake_key}'",
            "error_message": f"Auth failed with {fake_key}",
        }) + "\n",
        encoding="utf-8",
    )

    detail = load_run_detail("secret_run", log_dirs=[log_dir], results_dir=tmp_path / "results")
    dumped = json.dumps(detail)
    assert fake_key not in dumped
    assert "[REDACTED_API_KEY]" in dumped
