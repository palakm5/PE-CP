"""Unit tests for Phase E scalable benchmark generator."""

import ast
import json
from pathlib import Path
import pytest

from rlm_audit.benchmark.generator import generate_benchmark_repo


def test_benchmark_generation_sizes_and_ground_truth(tmp_path: Path):
    for size in [10, 50]:
        repo_dir, gt = generate_benchmark_repo(tmp_path, target_file_count=size, seed=42)
        assert repo_dir.exists()

        # Check total Python files
        py_files = list(repo_dir.glob("*.py"))
        assert len(py_files) == size

        # Check ground_truth.json
        gt_file = repo_dir / "ground_truth.json"
        assert gt_file.exists()
        saved_gt = json.loads(gt_file.read_text(encoding="utf-8"))
        assert len(saved_gt) == 6  # 3 single-file + 3 cross-file

        # Check scopes
        scopes = {item["scope"] for item in saved_gt}
        assert "single_file" in scopes
        assert "cross_file" in scopes


def test_benchmark_determinism(tmp_path: Path):
    repo1, gt1 = generate_benchmark_repo(tmp_path / "run1", target_file_count=10, seed=123)
    repo2, gt2 = generate_benchmark_repo(tmp_path / "run2", target_file_count=10, seed=123)

    assert gt1 == gt2

    files1 = sorted([f.name for f in repo1.glob("*.py")])
    files2 = sorted([f.name for f in repo2.glob("*.py")])
    assert files1 == files2

    for fname in files1:
        c1 = (repo1 / fname).read_text(encoding="utf-8")
        c2 = (repo2 / fname).read_text(encoding="utf-8")
        assert c1 == c2


def test_generated_code_is_valid_python(tmp_path: Path):
    repo_dir, _ = generate_benchmark_repo(tmp_path, target_file_count=50, seed=99)
    for py_file in repo_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        # Every generated file must parse without syntax error
        parsed = ast.parse(content, filename=py_file.name)
        assert parsed is not None


def test_ground_truth_lines_contain_planted_bugs(tmp_path: Path):
    repo_dir, gt = generate_benchmark_repo(tmp_path, target_file_count=20, seed=42)

    for item in gt:
        target_file = repo_dir / item["file"]
        assert target_file.exists()

        lines = target_file.read_text(encoding="utf-8").splitlines()
        line_idx = item["line"] - 1  # 0-indexed
        assert 0 <= line_idx < len(lines)

        planted_line = lines[line_idx]
        expected_evidence = item["evidence"]
        assert expected_evidence in planted_line or any(expected_evidence in l for l in lines[max(0, line_idx-1):line_idx+2])


def test_minimum_size_validation(tmp_path: Path):
    with pytest.raises(ValueError, match="target_file_count must be at least 10"):
        generate_benchmark_repo(tmp_path, target_file_count=5)
