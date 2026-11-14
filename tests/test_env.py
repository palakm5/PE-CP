"""Unit tests for rlm_audit.env helpers and path-escape restrictions."""

import json
from pathlib import Path
import tempfile
import pytest

from rlm_audit.env import (
    set_repo_root,
    list_files,
    read_file,
    grep,
    final,
    _resolve_safe_path,
)


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    """Create a temporary repository with sample files."""
    repo = tmp_path / "mock_repo"
    repo.mkdir()
    (repo / "main.py").write_text("print('hello')\n# line 2\n# line 3\n")
    sub = repo / "sub"
    sub.mkdir()
    (sub / "mod.py").write_text("SECRET = 'abc'\n")
    return repo


def test_list_files(sample_repo: Path):
    set_repo_root(sample_repo)
    files = list_files()
    assert "main.py" in files
    assert "sub/mod.py" in files


def test_read_file(sample_repo: Path):
    set_repo_root(sample_repo)
    content = read_file("main.py")
    assert "print('hello')" in content

    # Test line slicing: start=1, end=2 (0-indexed, should get line 2)
    slice_content = read_file("main.py", start=1, end=2)
    assert slice_content == "# line 2\n"


def test_grep(sample_repo: Path):
    set_repo_root(sample_repo)
    matches = grep(r"SECRET\s*=\s*'abc'")
    assert len(matches) == 1
    assert matches[0]["file"] == "sub/mod.py"
    assert matches[0]["line"] == 1
    assert "SECRET = 'abc'" in matches[0]["text"]


def test_path_escape_parent_directory(sample_repo: Path):
    set_repo_root(sample_repo)
    with pytest.raises(PermissionError):
        read_file("../other.txt")


def test_path_escape_absolute_path_outside(sample_repo: Path):
    set_repo_root(sample_repo)
    with pytest.raises(PermissionError):
        read_file("/etc/passwd")


def test_path_escape_symlink_outside(sample_repo: Path, tmp_path: Path):
    set_repo_root(sample_repo)
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("top secret outside")
    symlink_path = sample_repo / "leak_symlink.txt"
    symlink_path.symlink_to(outside_file)

    with pytest.raises(PermissionError):
        read_file("leak_symlink.txt")


def test_final_writes_output(sample_repo: Path, tmp_path: Path, monkeypatch):
    set_repo_root(sample_repo)
    out_file = tmp_path / "final_out.json"
    monkeypatch.setenv("RLM_FINAL_OUTPUT_FILE", str(out_file))

    findings = [{"file": "sub/mod.py", "line": 1, "category": "security", "severity": "high", "evidence": "secret"}]
    final(findings)

    assert out_file.exists()
    with out_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    assert data == findings
