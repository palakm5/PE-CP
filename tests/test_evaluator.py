"""Unit tests for Phase B stricter evaluator, evidence verification, and metrics."""

import json
from pathlib import Path
import subprocess
import sys
import pytest

from rlm_audit.evaluator import (
    evaluate_findings,
    save_evaluation_result,
    verify_evidence,
)


@pytest.fixture
def mock_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "test_repo"
    repo.mkdir()
    (repo / "auth.py").write_text(
        "import os\n"
        "# line 2\n"
        "# line 3\n"
        "# line 4\n"
        "# line 5\n"
        "# line 6\n"
        "SECRET_KEY = 'super_secret_token_12345'\n"
        "# line 8\n"
        "# line 9\n"
        "def login():\n"
        "    pass\n"
    )
    return repo


@pytest.fixture
def ground_truth() -> list[dict]:
    return [
        {
            "file": "auth.py",
            "line": 7,
            "category": "security",
            "severity": "high",
            "evidence": "SECRET_KEY = 'super_secret_token_12345'",
        }
    ]


def test_correct_match(mock_repo: Path, ground_truth: list[dict]):
    findings = [
        {
            "file": "auth.py",
            "line": 7,
            "category": "security",
            "severity": "high",
            "evidence": "SECRET_KEY = 'super_secret_token_12345'",
        }
    ]
    res = evaluate_findings(findings, ground_truth, repo_path=mock_repo, line_tolerance=3)
    assert res.metrics["true_positives"] == 1
    assert res.metrics["false_positives"] == 0
    assert res.metrics["false_negatives"] == 0
    assert res.metrics["precision"] == 1.0
    assert res.metrics["recall"] == 1.0
    assert res.metrics["f1"] == 1.0
    assert res.per_finding_verdicts[0].verdict == "TP"
    assert res.per_finding_verdicts[0].evidence_verified is True


def test_line_tolerance_match(mock_repo: Path, ground_truth: list[dict]):
    # Finding points to line 9 (difference of 2, within tolerance of 3)
    findings = [
        {
            "file": "auth.py",
            "line": 9,
            "category": "security",
            "severity": "high",
            "evidence": "SECRET_KEY = 'super_secret_token_12345'",
        }
    ]
    res = evaluate_findings(findings, ground_truth, repo_path=mock_repo, line_tolerance=3)
    assert res.metrics["true_positives"] == 1
    assert res.metrics["false_positives"] == 0
    assert res.metrics["precision"] == 1.0
    assert res.metrics["recall"] == 1.0


def test_wrong_line_fails_tolerance(mock_repo: Path, ground_truth: list[dict]):
    # Finding points to line 25 (difference of 18, outside tolerance of 3)
    findings = [
        {
            "file": "auth.py",
            "line": 25,
            "category": "security",
            "severity": "high",
            "evidence": "SECRET_KEY = 'super_secret_token_12345'",
        }
    ]
    res = evaluate_findings(findings, ground_truth, repo_path=mock_repo, line_tolerance=3)
    assert res.metrics["true_positives"] == 0
    assert res.metrics["false_positives"] == 1
    assert res.metrics["false_negatives"] == 1
    assert res.metrics["precision"] == 0.0
    assert res.metrics["recall"] == 0.0
    assert res.per_finding_verdicts[0].verdict == "FP"
    assert "outside tolerance" in res.per_finding_verdicts[0].reason


def test_wrong_category(mock_repo: Path, ground_truth: list[dict]):
    # Category is dead_code instead of security
    findings = [
        {
            "file": "auth.py",
            "line": 7,
            "category": "dead_code",
            "severity": "high",
            "evidence": "SECRET_KEY = 'super_secret_token_12345'",
        }
    ]
    res = evaluate_findings(findings, ground_truth, repo_path=mock_repo, line_tolerance=3)
    assert res.metrics["true_positives"] == 0
    assert res.metrics["false_positives"] == 1
    assert res.metrics["precision"] == 0.0
    assert res.per_finding_verdicts[0].verdict == "FP"
    assert "Category mismatch" in res.per_finding_verdicts[0].reason


def test_hallucinated_evidence(mock_repo: Path, ground_truth: list[dict]):
    # Correct file and category, but fabricated evidence not in file
    findings = [
        {
            "file": "auth.py",
            "line": 7,
            "category": "security",
            "severity": "critical",
            "evidence": "AWS_SECRET_ACCESS_KEY = 'AKIA123FAKEHALLUCINATED'",
        }
    ]
    res = evaluate_findings(findings, ground_truth, repo_path=mock_repo, line_tolerance=3)
    # Line and category match ground truth so it matches gt item, but evidence verification fails
    assert res.per_finding_verdicts[0].evidence_verified is False
    assert res.metrics["verified_evidence_count"] == 0


def test_duplicate_findings(mock_repo: Path, ground_truth: list[dict]):
    # Two identical findings for the same single ground truth item
    duplicate_findings = [
        {
            "file": "auth.py",
            "line": 7,
            "category": "security",
            "severity": "high",
            "evidence": "SECRET_KEY = 'super_secret_token_12345'",
        },
        {
            "file": "auth.py",
            "line": 7,
            "category": "security",
            "severity": "high",
            "evidence": "SECRET_KEY = 'super_secret_token_12345'",
        },
    ]
    res = evaluate_findings(duplicate_findings, ground_truth, repo_path=mock_repo, line_tolerance=3)
    # First is TP, second is duplicate FP
    assert res.metrics["true_positives"] == 1
    assert res.metrics["false_positives"] == 1
    assert res.metrics["false_negatives"] == 0
    # Precision = 1 / 2 = 0.5; Recall = 1 / 1 = 1.0; F1 = 2 * (0.5 * 1.0) / 1.5 = 0.6667
    assert res.metrics["precision"] == 0.5
    assert res.metrics["recall"] == 1.0
    assert abs(res.metrics["f1"] - 0.6667) < 1e-3
    assert res.per_finding_verdicts[0].verdict == "TP"
    assert res.per_finding_verdicts[1].verdict == "FP"
    assert "Duplicate" in res.per_finding_verdicts[1].reason


def test_save_evaluation_result(tmp_path: Path, mock_repo: Path, ground_truth: list[dict]):
    findings = [
        {
            "file": "auth.py",
            "line": 7,
            "category": "security",
            "severity": "high",
            "evidence": "SECRET_KEY = 'super_secret_token_12345'",
        }
    ]
    res = evaluate_findings(findings, ground_truth, repo_path=mock_repo, run_id="run_eval_save_test")
    out_dir = tmp_path / "results"
    out_file = save_evaluation_result(res, output_dir=out_dir)

    assert out_file.exists()
    assert out_file.name == "run_eval_save_test.json"

    saved_data = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved_data["run_id"] == "run_eval_save_test"
    assert saved_data["metrics"]["precision"] == 1.0
    assert len(saved_data["per_finding_verdicts"]) == 1


def test_cli_eval_subcommand(tmp_path: Path, mock_repo: Path):
    findings_file = tmp_path / "sample_findings.json"
    gt_file = tmp_path / "gt.json"

    gt_data = [
        {
            "file": "auth.py",
            "line": 7,
            "category": "security",
            "severity": "high",
            "evidence": "SECRET_KEY = 'super_secret_token_12345'",
        }
    ]
    gt_file.write_text(json.dumps(gt_data))
    findings_file.write_text(json.dumps(gt_data))

    proc = subprocess.run(
        [
            sys.executable,
            "cli.py",
            "eval",
            str(findings_file),
            str(gt_file),
            "--repo",
            str(mock_repo),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "EVALUATION REPORT:" in proc.stdout
    assert "Precision:          100.0%" in proc.stdout
    assert "Recall:             100.0%" in proc.stdout
    assert "F1 Score:           100.0%" in proc.stdout
    assert "Saved evaluation metrics to:" in proc.stdout
