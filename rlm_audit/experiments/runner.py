"""Experiment runner for benchmarking RLM and baseline audit methods."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable
import yaml

from rlm_audit.baselines import audit_repo
from rlm_audit.benchmark.generator import generate_benchmark_repo
from rlm_audit.evaluator import evaluate_findings


CSV_COLUMNS = [
    "method",
    "size",
    "rep",
    "recall",
    "precision",
    "recall_single_file",
    "recall_cross_file",
    "tokens",
    "cost",
    "latency",
    "final_status",
]


@dataclass
class ExperimentConfig:
    methods: list[str] = field(default_factory=lambda: ["rlm", "long_context", "per_file", "agent", "bandit"])
    repo_sizes: list[int] = field(default_factory=lambda: [10, 50, 200, 1000])
    repetitions: int = 5
    seed: int = 42
    output_dir: str = "experiments"
    benchmark_dir: str = "benchmark_repos"
    output_csv: str = "results.csv"
    max_cost_usd: float = 10.0
    model: str | None = None
    sub_model: str | None = None
    no_failover: bool = True
    max_iters: int = 15
    timeout: float = 30.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        config_path = Path(path).resolve()
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        # Filter out unknown keys
        valid_keys = set(cls.__annotations__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid_keys}
        return cls(**filtered)


def compute_granular_metrics(
    findings: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    repo_path: Path | None = None,
    line_tolerance: int = 3,
) -> dict[str, float]:
    """Compute overall recall, precision, single-file recall, and cross-file recall."""
    eval_res = evaluate_findings(
        findings=findings,
        ground_truth=ground_truth,
        repo_path=repo_path,
        line_tolerance=line_tolerance,
    )

    # Classify ground truth targets into single-file vs cross-file
    single_gt: list[dict[str, Any]] = []
    cross_gt: list[dict[str, Any]] = []
    for gt in ground_truth:
        scope = gt.get("scope")
        b_type = gt.get("bug_type")
        if scope == "single_file" or b_type in {"hardcoded_secret", "sql_injection", "unused_function"}:
            single_gt.append(gt)
        else:
            cross_gt.append(gt)

    # Count matched True Positives by scope
    matched_tp_gt: list[dict[str, Any]] = [
        v.matched_ground_truth
        for v in eval_res.per_finding_verdicts
        if v.verdict == "TP" and v.matched_ground_truth is not None
    ]

    tp_single = sum(
        1 for gt in matched_tp_gt
        if gt.get("scope") == "single_file" or gt.get("bug_type") in {"hardcoded_secret", "sql_injection", "unused_function"}
    )
    tp_cross = sum(
        1 for gt in matched_tp_gt
        if gt.get("scope") == "cross_file" or gt.get("bug_type") in {"signature_mismatch", "skipped_validation", "inconsistent_return_type"}
    )

    recall_single = round(tp_single / len(single_gt), 4) if len(single_gt) > 0 else 0.0
    recall_cross = round(tp_cross / len(cross_gt), 4) if len(cross_gt) > 0 else 0.0

    return {
        "recall": eval_res.metrics["recall"],
        "precision": eval_res.metrics["precision"],
        "recall_single_file": recall_single,
        "recall_cross_file": recall_cross,
        "true_positives": eval_res.metrics["true_positives"],
        "false_positives": eval_res.metrics["false_positives"],
        "misses": eval_res.metrics["false_negatives"],
    }


def load_existing_results(csv_path: Path) -> tuple[set[tuple[str, int, int]], float]:
    """Read results.csv to get already-completed (method, size, rep) tuples and total cost."""
    completed: set[tuple[str, int, int]] = set()
    total_cost: float = 0.0

    if not csv_path.exists():
        return completed, total_cost

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                method = row.get("method", "").strip().lower()
                size = int(row.get("size", 0))
                rep = int(row.get("rep", 0))
                cost = float(row.get("cost", 0.0))
                completed.add((method, size, rep))
                total_cost += cost
            except (ValueError, TypeError):
                continue

    return completed, total_cost


def _parse_run_summary_log(log_path: Path) -> tuple[int, float, str]:
    """Extract tokens, cost, and final status from a run's JSONL log."""
    tokens = 0
    cost = 0.0
    final_status = "unknown"

    if not log_path.exists():
        return tokens, cost, final_status

    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            if record.get("record_type") == "run_summary":
                tokens = record.get("total_tokens", tokens)
                cost = record.get("estimated_cost", cost)
                final_status = record.get("final_status", final_status)

    return tokens, cost, final_status


def run_experiment(
    config: ExperimentConfig,
    dry_run: bool = False,
    audit_fn: Callable[..., list[dict[str, Any]]] | None = None,
    log_callback: Callable[[str], None] | None = None,
) -> Path:
    """Execute the full benchmark experiment matrix with resumability, rate-limit backoff, and cost cap."""
    log = log_callback or print
    audit_caller = audit_fn or audit_repo

    out_dir = Path(config.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_dir = Path(config.benchmark_dir).resolve()
    bench_dir.mkdir(parents=True, exist_ok=True)
    csv_file = out_dir / config.output_csv

    # Initialize CSV header if not exists
    if not csv_file.exists():
        with csv_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_COLUMNS)

    completed_runs, cumulative_cost = load_existing_results(csv_file)
    log(f"Loaded {len(completed_runs)} previous run(s) from {csv_file.name}. Cumulative cost so far: ${cumulative_cost:.4f}")

    # Ensure benchmark repositories are generated
    repo_paths: dict[int, Path] = {}
    ground_truths: dict[int, list[dict[str, Any]]] = {}

    for size in config.repo_sizes:
        repo_name = f"benchmark_repo_{size}files_seed{config.seed}"
        r_dir = bench_dir / repo_name
        gt_path = r_dir / "ground_truth.json"

        if r_dir.exists() and gt_path.exists():
            with gt_path.open("r", encoding="utf-8") as f:
                gt_data = json.load(f)
            repo_paths[size] = r_dir
            ground_truths[size] = gt_data
        else:
            log(f"Generating benchmark repository ({size} files)...")
            created_dir, gt_data = generate_benchmark_repo(bench_dir, target_file_count=size, seed=config.seed)
            repo_paths[size] = created_dir
            ground_truths[size] = gt_data

    # Generate full matrix of tasks: (method, size, rep)
    total_planned = len(config.methods) * len(config.repo_sizes) * config.repetitions
    pending_tasks: list[tuple[str, int, int]] = []

    for size in config.repo_sizes:
        for method in config.methods:
            for rep in range(1, config.repetitions + 1):
                m_key = method.lower()
                if (m_key, size, rep) not in completed_runs:
                    pending_tasks.append((m_key, size, rep))

    log(f"Experiment matrix: {total_planned} total cells | {len(completed_runs)} completed | {len(pending_tasks)} pending")

    if dry_run:
        log("DRY RUN mode: Plan preview:")
        for m, s, r in pending_tasks:
            log(f"  [PENDING] method={m:<12} size={s:<4} rep={r}")
        return csv_file

    # Run loop
    for m_idx, (method, size, rep) in enumerate(pending_tasks, start=1):
        if cumulative_cost >= config.max_cost_usd:
            log(f"\n[COST CAP HIT] Cumulative cost ${cumulative_cost:.4f} exceeded max cap of ${config.max_cost_usd:.4f}. Halting experiment.")
            break

        repo_path = repo_paths[size]
        gt_data = ground_truths[size]
        run_id = f"exp_{method}_{size}f_rep{rep}_{int(time.time())}"
        log_dir = out_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        run_log_file = log_dir / f"{run_id}.jsonl"

        log(f"\n>>> [{m_idx}/{len(pending_tasks)}] Running method={method.upper()} on {size} files (rep {rep}/{config.repetitions})")

        # Rate limit retry wrapper with exponential backoff
        findings: list[dict[str, Any]] = []
        final_status = "completed"
        t0 = time.perf_counter()
        retries = 3
        backoff_delay = 5.0

        for attempt in range(1, retries + 1):
            try:
                findings = audit_caller(
                    method=method,
                    repo_path=repo_path,
                    root_model=config.model,
                    max_iters=config.max_iters,
                    timeout=config.timeout,
                    no_failover=config.no_failover,
                    run_id=run_id,
                    log_dir=log_dir,
                )
                break
            except Exception as err:
                err_msg = str(err)
                log(f"  [Attempt {attempt}/{retries}] Encountered error: {err_msg}")
                if "429" in err_msg or "rate_limit" in err_msg.lower() or "otpm" in err_msg.lower():
                    if attempt < retries:
                        log(f"  Rate limit hit. Backing off for {backoff_delay:.1f}s before retry...")
                        time.sleep(backoff_delay)
                        backoff_delay *= 2
                        continue
                final_status = "crashed"
                break

        latency = round(time.perf_counter() - t0, 2)

        # Extract tokens and cost from log summary
        tokens, run_cost, log_status = _parse_run_summary_log(run_log_file)
        if log_status != "unknown" and final_status != "crashed":
            final_status = log_status

        # Evaluate against ground truth
        metrics = compute_granular_metrics(findings, gt_data, repo_path=repo_path)
        recall = metrics["recall"]
        precision = metrics["precision"]
        rec_single = metrics["recall_single_file"]
        rec_cross = metrics["recall_cross_file"]

        cumulative_cost = round(cumulative_cost + run_cost, 6)

        # Append immediately to CSV
        row_data = [
            method,
            size,
            rep,
            recall,
            precision,
            rec_single,
            rec_cross,
            tokens,
            round(run_cost, 6),
            latency,
            final_status,
        ]

        with csv_file.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row_data)

        log(f"  Results: recall={recall*100:.1f}% (single={rec_single*100:.1f}%, cross={rec_cross*100:.1f}%) | "
            f"precision={precision*100:.1f}% | tokens={tokens} | cost=${run_cost:.4f} | status={final_status}")

    return csv_file
