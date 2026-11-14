"""Unit tests for rlm_audit.sandbox subprocess execution, timeout, and truncation."""

from pathlib import Path
import pytest

from rlm_audit.sandbox import run_code, truncate_output


@pytest.fixture
def dummy_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "dummy_repo"
    repo.mkdir()
    (repo / "hello.py").write_text("print('inside repo')\n")
    return repo


def test_run_code_success(dummy_repo: Path):
    code = "print('Hello from sandbox!')"
    result = run_code(code, dummy_repo)
    assert result.exit_code == 0
    assert "Hello from sandbox!" in result.stdout
    assert not result.timed_out
    assert not result.is_final


def test_run_code_with_env_helpers(dummy_repo: Path):
    code = (
        "files = list_files()\n"
        "print('Files:', files)\n"
        "content = read_file('hello.py')\n"
        "print('Content:', content.strip())\n"
        "final([{'test': 'ok'}])\n"
    )
    result = run_code(code, dummy_repo)
    assert result.exit_code == 0
    assert "Files: ['hello.py']" in result.stdout
    assert "Content: print('inside repo')" in result.stdout
    assert result.is_final
    assert result.final_output == [{"test": "ok"}]


def test_run_code_timeout(dummy_repo: Path):
    code = (
        "import time\n"
        "time.sleep(5)\n"
    )
    result = run_code(code, dummy_repo, timeout=0.5)
    assert result.timed_out
    assert result.exit_code == -1
    assert "timed out after 0.5s" in result.combined_output


def test_run_code_output_truncation(dummy_repo: Path):
    code = "print('A' * 2000)"
    result = run_code(code, dummy_repo, max_output_chars=500)
    assert len(result.combined_output) > 500  # Truncated content + notification banner
    assert "[... Output truncated:" in result.combined_output
    assert "additional characters omitted" in result.combined_output


def test_truncate_output_utility():
    short_text = "Hello world"
    assert truncate_output(short_text, max_chars=50) == short_text

    long_text = "x" * 100
    truncated = truncate_output(long_text, max_chars=40)
    assert len(truncated.split("\n\n")[0]) == 40
    assert "[... Output truncated: 60 additional characters omitted ...]" in truncated


def test_temp_dir_isolation(dummy_repo: Path):
    # Model code writing a file should NOT write it to repo
    code = (
        "with open('unauthorized.txt', 'w') as f:\n"
        "    f.write('dirty')\n"
    )
    result = run_code(code, dummy_repo)
    assert result.exit_code == 0
    assert not (dummy_repo / "unauthorized.txt").exists()
