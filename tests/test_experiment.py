"""Tests for experiment runner, metrics calculation, and plotting."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import pytest

from rlm_audit.experiments.runner import (
    CSV_COLUMNS,
    ExperimentConfig,
    compute_granular_metrics,
    load_existing_results,
    run_experiment,
)
from scripts.plot_results import compute_stats, generate_plots, load_and_aggregate_results


def test_experiment_config_loading(tmp_path: Path):
    yaml_content = """
methods:
  - bandit
  - rlm
repo_sizes:
  - 10
repetitions: 3
seed: 123
max_cost_usd: 2.5
"""
    cfg_file = tmp_path / "test_cfg.yaml"
    cfg_file.write_text(yaml_content, encoding="utf-8")

    cfg = ExperimentConfig.from_yaml(cfg_file)
    assert cfg.methods == ["bandit", "rlm"]
    assert cfg.repo_sizes == [10]
    assert cfg.repetitions == 3
    assert cfg.seed == 123
    assert cfg.max_cost_usd == 2.5
    assert cfg.no_failover is True  # default


def test_compute_granular_metrics():
    # 2 single-file bugs, 2 cross-file bugs
    ground_truth = [
        {"file": "auth.py", "line": 10, "category": "security", "scope": "single_file", "bug_type": "hardcoded_secret"},
        {"file": "db.py", "line": 20, "category": "security", "scope": "single_file", "bug_type": "sql_injection"},
        {"file": "service.py", "line": 30, "category": "logic", "scope": "cross_file", "bug_type": "signature_mismatch"},
        {"file": "worker.py", "line": 40, "category": "logic", "scope": "cross_file", "bug_type": "skipped_validation"},
    ]

    # Findings: found auth.py (single) and service.py (cross)
    findings = [
        {"file": "auth.py", "line": 10, "category": "security", "evidence": "token = 123"},
        {"file": "service.py", "line": 30, "category": "logic", "evidence": "def foo()"},
    ]

    metrics = compute_granular_metrics(findings, ground_truth)
    assert metrics["true_positives"] == 2
    assert metrics["recall"] == 0.5  # 2 / 4
    assert metrics["recall_single_file"] == 0.5  # 1 / 2
    assert metrics["recall_cross_file"] == 0.5  # 1 / 2
    assert metrics["precision"] == 1.0


def test_resumability_skips_completed_runs(tmp_path: Path):
    csv_file = tmp_path / "results.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        # Record completed bandit size 10 rep 1
        writer.writerow(["bandit", 10, 1, 0.67, 1.0, 0.67, 0.67, 0, 0.0, 0.5, "completed"])

    completed, cost = load_existing_results(csv_file)
    assert ("bandit", 10, 1) in completed
    assert cost == 0.0

    # Mock audit function to track calls
    calls: list[tuple[str, int, int]] = []

    def mock_audit(method, repo_path, run_id, log_dir, **kwargs):
        # determine rep from run_id
        rep = 1 if "rep1" in run_id else 2
        calls.append((method, 10, rep))
        return []

    cfg = ExperimentConfig(
        methods=["bandit"],
        repo_sizes=[10],
        repetitions=2,
        output_dir=str(tmp_path),
        benchmark_dir=str(tmp_path / "bench"),
        output_csv="results.csv",
    )

    run_experiment(cfg, audit_fn=mock_audit)

    # Only rep 2 should have run, rep 1 was skipped!
    assert calls == [("bandit", 10, 2)]

    # CSV should now have 2 rows
    completed_after, _ = load_existing_results(csv_file)
    assert len(completed_after) == 2
    assert ("bandit", 10, 1) in completed_after
    assert ("bandit", 10, 2) in completed_after


def test_global_cost_cap_halts_experiment(tmp_path: Path):
    csv_file = tmp_path / "results.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        # Prior cost is already $0.05
        writer.writerow(["bandit", 10, 1, 0.5, 0.5, 0.5, 0.5, 100, 0.05, 1.0, "completed"])

    executed = []

    def mock_audit(method, repo_path, run_id, log_dir, **kwargs):
        executed.append(run_id)
        # write fake summary log with cost $0.06
        log_file = Path(log_dir) / f"{run_id}.jsonl"
        with log_file.open("w", encoding="utf-8") as f:
            f.write(json.dumps({
                "record_type": "run_summary",
                "run_id": run_id,
                "total_tokens": 500,
                "estimated_cost": 0.06,
                "final_status": "completed",
            }) + "\n")
        return []

    cfg = ExperimentConfig(
        methods=["rlm"],
        repo_sizes=[10],
        repetitions=3,
        max_cost_usd=0.08,  # $0.05 initial + $0.06 first run = $0.11 > $0.08
        output_dir=str(tmp_path),
        benchmark_dir=str(tmp_path / "bench"),
        output_csv="results.csv",
    )

    run_experiment(cfg, audit_fn=mock_audit)

    # First run executes (cost becomes $0.11), subsequent runs should be halted
    assert len(executed) == 1


def test_plotting_script(tmp_path: Path):
    csv_file = tmp_path / "results.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        writer.writerow(["rlm", 10, 1, 1.0, 0.75, 1.0, 1.0, 12000, 0.0025, 10.0, "completed"])
        writer.writerow(["rlm", 10, 2, 0.8, 0.80, 1.0, 0.6, 11000, 0.0022, 9.5, "completed"])
        writer.writerow(["bandit", 10, 1, 0.67, 1.0, 1.0, 0.33, 0, 0.0, 0.2, "completed"])
        writer.writerow(["bandit", 10, 2, 0.67, 1.0, 1.0, 0.33, 0, 0.0, 0.2, "completed"])

    data = load_and_aggregate_results(csv_file)
    assert "rlm" in data
    assert "bandit" in data

    r_mean, r_std = compute_stats(data["rlm"][10]["recall"])
    assert r_mean == 0.9
    assert r_std > 0

    plots_dir = tmp_path / "plots"
    recall_plot, cost_plot = generate_plots(csv_file, plots_dir)

    assert recall_plot.exists()
    assert cost_plot.exists()
    assert recall_plot.stat().st_size > 1000
    assert cost_plot.stat().st_size > 1000
