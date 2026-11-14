"""Unit tests for the RLM loop orchestration."""

from pathlib import Path
from unittest.mock import patch
import pytest

from rlm_audit.loop import extract_python_code, run_rlm


def test_extract_python_code():
    text = (
        "Here is my code to check files:\n"
        "```python\n"
        "files = list_files()\n"
        "print(files)\n"
        "```\n"
        "Hope this helps!"
    )
    code = extract_python_code(text)
    assert code == "files = list_files()\nprint(files)"


def test_extract_python_code_no_code():
    text = "Just some text without any code block."
    assert extract_python_code(text) is None


def test_run_rlm_with_mock_llm(tmp_path: Path):
    repo = tmp_path / "mock_repo"
    repo.mkdir()
    (repo / "secret.py").write_text("API_KEY = '12345'\n")

    # Sequence of mock LLM responses
    responses = [
        "```python\nfiles = list_files()\nprint(files)\n```",
        "```python\nfindings = [{'file': 'secret.py', 'line': 1, 'category': 'security', 'severity': 'high', 'evidence': 'API_KEY'}]\nfinal(findings)\n```",
    ]

    with patch("rlm_audit.loop.call_llm", side_effect=responses):
        findings = run_rlm(
            task="Find secrets",
            repo_path=repo,
            root_model="test-model",
            max_iters=5,
            log_dir=tmp_path / "logs",
        )

    assert len(findings) == 1
    assert findings[0]["file"] == "secret.py"
    assert findings[0]["category"] == "security"
