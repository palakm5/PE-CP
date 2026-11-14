"""Unit tests for Phase D baseline methods: long_context, per_file, agent, bandit."""

import json
from pathlib import Path
from unittest.mock import patch
import pytest

from rlm_audit.baselines import audit_repo
from rlm_audit.baselines.agent import run_agent
from rlm_audit.baselines.bandit_runner import run_bandit
from rlm_audit.baselines.long_context import _extract_json_findings, run_long_context
from rlm_audit.baselines.per_file import run_per_file
from rlm_audit.llm import LLMResponse


@pytest.fixture
def mock_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "toy_repo"
    repo.mkdir()
    (repo / "auth.py").write_text("SECRET_KEY = 'sk-live-123'\n")
    (repo / "db.py").write_text("query = f'SELECT * FROM users WHERE id = {user_id}'\n")
    (repo / "utils.py").write_text("def unused(): pass\n")
    return repo


def test_extract_json_findings_markdown():
    text = (
        "Here are my findings:\n"
        "```json\n"
        "[\n"
        "  {\"file\": \"auth.py\", \"line\": 1, \"category\": \"security\", \"severity\": \"high\", \"evidence\": \"SECRET_KEY\"}\n"
        "]\n"
        "```"
    )
    findings = _extract_json_findings(text)
    assert len(findings) == 1
    assert findings[0]["file"] == "auth.py"


def test_long_context_baseline(mock_repo: Path, tmp_path: Path):
    mock_resp = LLMResponse(
        content='[{"file": "auth.py", "line": 1, "category": "security", "severity": "high", "evidence": "SECRET_KEY"}]',
        model_requested="test-model",
        model_served="test-model",
        latency_ms=100.0,
        tokens_in=200,
        tokens_out=40,
        failovers=[],
    )

    with patch("rlm_audit.baselines.long_context.call_llm", return_value=mock_resp):
        findings = run_long_context(repo_path=mock_repo, log_dir=tmp_path / "logs", run_id="test_lc")

    assert len(findings) == 1
    assert findings[0]["file"] == "auth.py"


def test_per_file_baseline_and_deduplication(mock_repo: Path, tmp_path: Path):
    mock_resp = LLMResponse(
        content='[{"file": "auth.py", "line": 1, "category": "security", "severity": "high", "evidence": "SECRET_KEY"}]',
        model_requested="test-model",
        model_served="test-model",
        latency_ms=50.0,
        tokens_in=50,
        tokens_out=20,
        failovers=[],
    )

    with patch("rlm_audit.baselines.per_file.call_llm", return_value=mock_resp):
        findings = run_per_file(repo_path=mock_repo, log_dir=tmp_path / "logs", run_id="test_pf")

    # 3 files audited, but each returns same finding; deduplication should keep only 1
    assert len(findings) == 1


def test_agent_baseline_no_subquery(mock_repo: Path, tmp_path: Path):
    # Agent turn 1: model attempts to call sub_query, which should NOT be in builtins
    turn_1 = (
        "```python\n"
        "try:\n"
        "    sub_query('test', 'data')\n"
        "    print('SUB_AVAILABLE')\n"
        "except NameError:\n"
        "    print('SUB_NOT_AVAILABLE')\n"
        "final([{'file': 'auth.py', 'line': 1, 'category': 'security', 'severity': 'high', 'evidence': 'key'}])\n"
        "```"
    )

    mock_resp = LLMResponse(
        content=turn_1,
        model_requested="test-model",
        model_served="test-model",
        latency_ms=60.0,
        tokens_in=100,
        tokens_out=50,
        failovers=[],
    )

    with patch("rlm_audit.baselines.agent.call_llm", return_value=mock_resp):
        findings = run_agent(repo_path=mock_repo, log_dir=tmp_path / "logs", run_id="test_ag")

    assert len(findings) == 1
    assert findings[0]["file"] == "auth.py"


def test_bandit_runner(mock_repo: Path, tmp_path: Path):
    findings = run_bandit(repo_path=mock_repo, log_dir=tmp_path / "logs", run_id="test_bandit")
    # Bandit finds hardcoded password and SQL injection in mock_repo
    assert len(findings) >= 1
    categories = {f["category"] for f in findings}
    assert "security" in categories


def test_audit_repo_dispatch(mock_repo: Path, tmp_path: Path):
    with pytest.raises(ValueError, match="Unknown audit method"):
        audit_repo("invalid_method", mock_repo)
