#!/usr/bin/env python3
"""Command-line interface for the RLM Code Auditor and Baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from rlm_audit.baselines import audit_repo
from rlm_audit.benchmark import generate_benchmark_repo
from rlm_audit.evaluator import evaluate_findings, save_evaluation_result
from rlm_audit.experiments import ExperimentConfig, run_experiment


def parse_target_file(path: Path) -> tuple[list[dict[str, Any]], str, dict[str, Any], float, int]:
    """Parse a findings JSON file or audit JSONL log file.

    Returns:
        (findings, run_id, models, cost, tokens)
    """
    if not path.exists():
        raise FileNotFoundError(f"Target file not found: {path}")

    # Check if JSONL
    if path.suffix.lower() == ".jsonl":
        findings: list[dict[str, Any]] = []
        run_id = path.stem
        models: dict[str, Any] = {}
        tokens = 0
        cost = 0.0

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if record.get("record_type") == "run_summary":
                    run_id = record.get("run_id", run_id)
                    tokens = record.get("total_tokens", tokens)
                    cost = record.get("estimated_cost", cost)
                    models = {
                        "requested": record.get("model_requested"),
                        "served": record.get("model_served"),
                    }
                elif record.get("is_final") and record.get("final_findings"):
                    data = record["final_findings"]
                    if isinstance(data, list):
                        findings = data

        return findings, run_id, models, cost, tokens

    # Otherwise parse as JSON
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data, path.stem, {}, 0.0, 0
    if isinstance(data, dict):
        findings = data.get("findings", data.get("final_findings", []))
        run_id = data.get("run_id", path.stem)
        models = data.get("models", {})
        cost = data.get("cost", 0.0)
        tokens = data.get("tokens", 0)
        return findings, run_id, models, cost, tokens

    return [], path.stem, {}, 0.0, 0


def print_evaluation_summary(result) -> None:
    """Print a clean human-readable summary of evaluation metrics."""
    m = result.metrics
    print("\n" + "=" * 65)
    print(f"EVALUATION REPORT: {result.run_id}")
    print("=" * 65)
    print(f"Target Repo:        {result.repo}")
    print(f"Ground Truth Items: {m['ground_truth_total']}")
    print(f"Reported Findings:  {m['findings_total']}")
    print("-" * 65)
    print(f"True Positives:     {m['true_positives']}")
    print(f"False Positives:    {m['false_positives']}")
    print(f"Misses (FN):        {m['false_negatives']}")
    print(f"Verified Evidence:  {m['verified_evidence_count']}/{m['findings_total']}")
    print("-" * 65)
    print(f"Precision:          {m['precision'] * 100:.1f}%")
    print(f"Recall:             {m['recall'] * 100:.1f}%")
    print(f"F1 Score:           {m['f1'] * 100:.1f}%")

    if result.per_finding_verdicts:
        print("\nFinding Verdicts:")
        for idx, v in enumerate(result.per_finding_verdicts, 1):
            f = v.finding
            ev_icon = "✓ verified" if v.evidence_verified else "✗ unverified"
            status_icon = "✅ TP" if v.verdict == "TP" else "❌ FP"
            print(f"  #{idx} [{status_icon}] {f.get('file')}:{f.get('line')} ({f.get('category')}) - Evidence: {ev_icon}")
            if v.verdict == "FP":
                print(f"      Reason: {v.reason}")

    if result.misses:
        print("\nMissed Ground Truth Items:")
        for idx, miss in enumerate(result.misses, 1):
            print(f"  • {miss.get('file')}:{miss.get('line')} [{miss.get('category')}] ({miss.get('severity')})")
            print(f"    Expected: {miss.get('evidence')[:70]}...")

    print("=" * 65 + "\n")


def handle_eval(
    target_file: Path,
    ground_truth_file: Path,
    tolerance: int = 3,
    repo_arg: str | None = None,
) -> None:
    """Execute evaluation against ground truth and write results/<run_id>.json."""
    if not ground_truth_file.exists():
        print(f"Error: Ground truth file not found: {ground_truth_file}", file=sys.stderr)
        sys.exit(1)

    try:
        with ground_truth_file.open("r", encoding="utf-8") as f:
            ground_truth = json.load(f)
    except Exception as exc:
        print(f"Error reading ground truth file: {exc}", file=sys.stderr)
        sys.exit(1)

    findings, run_id, models, cost, tokens = parse_target_file(target_file)

    if repo_arg:
        repo_path = Path(repo_arg).resolve()
    elif (ground_truth_file.parent / "app.py").exists():
        repo_path = ground_truth_file.parent.resolve()
    else:
        repo_path = Path(".").resolve()

    result = evaluate_findings(
        findings=findings,
        ground_truth=ground_truth,
        repo_path=repo_path,
        line_tolerance=tolerance,
        run_id=run_id,
        models=models,
        cost=cost,
        tokens=tokens,
    )

    out_path = save_evaluation_result(result)
    print_evaluation_summary(result)
    print(f"Saved evaluation metrics to: {out_path}\n")


def report_log(log_path: Path) -> None:
    """Read a JSONL audit log and print a concise summary."""
    if not log_path.exists():
        print(f"Error: Log file not found: {log_path}", file=sys.stderr)
        sys.exit(1)

    steps: list[dict[str, Any]] = []
    summary_record: dict[str, Any] | None = None
    all_findings: list[dict[str, Any]] = []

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
                summary_record = record
            else:
                steps.append(record)
                if record.get("is_final") and record.get("final_findings"):
                    findings_data = record["final_findings"]
                    if isinstance(findings_data, list):
                        all_findings = findings_data

    run_id = steps[0].get("run_id") if steps else (summary_record.get("run_id") if summary_record else "unknown")
    final_status = summary_record.get("final_status") if summary_record else ("final_called" if all_findings else "incomplete")
    total_iters = len(steps)

    total_tokens_in = summary_record.get("tokens_in", sum(s.get("tokens_in", 0) for s in steps)) if summary_record else sum(s.get("tokens_in", 0) for s in steps)
    total_tokens_out = summary_record.get("tokens_out", sum(s.get("tokens_out", 0) for s in steps)) if summary_record else sum(s.get("tokens_out", 0) for s in steps)
    total_tokens = total_tokens_in + total_tokens_out
    total_cost = summary_record.get("estimated_cost", sum(s.get("estimated_cost", 0.0) for s in steps)) if summary_record else sum(s.get("estimated_cost", 0.0) for s in steps)

    exec_status_counts: dict[str, int] = {}
    truncated_count = 0
    failover_list: list[dict[str, str]] = []

    for s in steps:
        st = s.get("exec_status", "unknown")
        exec_status_counts[st] = exec_status_counts.get(st, 0) + 1
        if s.get("output_truncated"):
            truncated_count += 1
        for fo in s.get("failovers", []):
            if fo not in failover_list:
                failover_list.append(fo)

    print("\n" + "=" * 65)
    print(f"AUDIT RUN REPORT: {run_id}")
    print("=" * 65)
    print(f"Final Status:       {final_status.upper()}")
    print(f"Total Iterations:   {total_iters}")
    print(f"Execution Status:   {', '.join(f'{k}: {v}' for k, v in exec_status_counts.items()) if exec_status_counts else 'None'}")
    print(f"Output Truncations: {truncated_count}")
    print(f"Tokens (In / Out):  {total_tokens_in:,} / {total_tokens_out:,} (Total: {total_tokens:,})")
    print(f"Estimated Cost:     ${total_cost:.6f}")

    if failover_list:
        print("\nFailover Incidents:")
        for fo in failover_list:
            print(f"  • {fo.get('from_model')} -> {fo.get('to_model')} ({fo.get('reason')})")

    print(f"\nFindings Count:     {len(all_findings)}")
    if all_findings:
        print("-" * 65)
        for idx, f in enumerate(all_findings, 1):
            print(f"  #{idx} [{f.get('category', 'unknown').upper()}] {f.get('file')}:{f.get('line', '?')}")
            print(f"     Severity: {f.get('severity', 'unknown')} | Evidence: {str(f.get('evidence', ''))[:80]}")
    print("=" * 65 + "\n")


def compare_all_methods(
    repo_path: Path,
    ground_truth_file: Path | None = None,
    root_model: str | None = None,
    no_failover: bool = False,
) -> None:
    """Run all methods on repo and output a side-by-side comparison table."""
    methods = ["rlm", "long_context", "per_file", "agent", "bandit"]
    rows: list[dict[str, Any]] = []

    gt_path = ground_truth_file or (repo_path / "toy_repo_ground_truth.json")
    ground_truth: list[dict[str, Any]] = []
    if gt_path.exists():
        try:
            with gt_path.open("r", encoding="utf-8") as f:
                ground_truth = json.load(f)
        except Exception:
            pass

    print(f"\nRunning comparison across {len(methods)} methods on {repo_path}...")

    for method in methods:
        run_id = f"cmp_{method}_{repo_path.name}"
        log_file = Path("logs") / f"{run_id}.jsonl"

        try:
            findings = audit_repo(
                method=method,
                repo_path=repo_path,
                root_model=root_model,
                no_failover=no_failover,
                run_id=run_id,
            )
        except Exception as exc:
            print(f"[{method}] Error: {exc}")
            findings = []

        # Parse metrics from generated log
        tokens = 0
        cost = 0.0
        iters = 1
        if log_file.exists():
            try:
                for line in log_file.read_text().splitlines():
                    rec = json.loads(line)
                    if rec.get("record_type") == "run_summary":
                        tokens = rec.get("total_tokens", 0)
                        cost = rec.get("estimated_cost", 0.0)
                        iters = rec.get("iteration", 1)
            except Exception:
                pass

        # Evaluate against ground truth
        if ground_truth:
            eval_res = evaluate_findings(
                findings=findings,
                ground_truth=ground_truth,
                repo_path=repo_path,
                run_id=run_id,
            )
            tp = eval_res.metrics["true_positives"]
            fn = eval_res.metrics["false_negatives"]
            prec = eval_res.metrics["precision"] * 100
            rec = eval_res.metrics["recall"] * 100
            f1 = eval_res.metrics["f1"] * 100
        else:
            tp, fn, prec, rec, f1 = len(findings), 0, 0.0, 0.0, 0.0

        rows.append({
            "Method": method.upper(),
            "Found / Total": f"{tp}/{len(ground_truth)}" if ground_truth else f"{tp}",
            "Missed": fn if ground_truth else 0,
            "Precision": f"{prec:.1f}%" if ground_truth else "N/A",
            "Recall": f"{rec:.1f}%" if ground_truth else "N/A",
            "F1": f"{f1:.1f}%" if ground_truth else "N/A",
            "Tokens": f"{tokens:,}",
            "Cost ($)": f"${cost:.4f}",
            "Iterations": iters,
        })

    # Print comparison table
    print("\n" + "=" * 90)
    print("METHOD COMPARISON TABLE")
    print("=" * 90)
    headers = ["Method", "Found / Total", "Missed", "Precision", "Recall", "F1", "Tokens", "Cost ($)", "Iterations"]
    col_widths = [14, 15, 8, 11, 10, 8, 10, 11, 12]

    header_str = " | ".join(h.ljust(w) for h, w in zip(headers, col_widths))
    print(header_str)
    print("-+-".join("-" * w for w in col_widths))

    for r in rows:
        line_str = " | ".join(str(r[h]).ljust(w) for h, w in zip(headers, col_widths))
        print(line_str)
    print("=" * 90 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="RLM Code Auditor and Baseline Methods")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: audit
    audit_parser = subparsers.add_parser("audit", help="Audit a repository using chosen method")
    audit_parser.add_argument("repo_path", type=str, help="Path to repository to audit")
    audit_parser.add_argument(
        "--method",
        type=str,
        default="rlm",
        choices=["rlm", "long_context", "per_file", "agent", "bandit"],
        help="Audit method (default: rlm)",
    )
    audit_parser.add_argument("--model", type=str, default=None, help="Root LLM model identifier")
    audit_parser.add_argument("--max-iters", type=int, default=15, help="Maximum RLM/Agent iterations (default: 15)")
    audit_parser.add_argument("--timeout", type=float, default=30.0, help="Per-execution timeout in seconds")
    audit_parser.add_argument("--no-failover", action="store_true", help="Disable fallback models on error")
    audit_parser.add_argument("--json", action="store_true", help="Output only raw JSON findings")

    # Subcommand: compare-methods
    cmp_parser = subparsers.add_parser("compare-methods", help="Run all 5 audit methods and print comparison table")
    cmp_parser.add_argument("repo_path", type=str, help="Path to repository to audit")
    cmp_parser.add_argument("--ground-truth", type=str, default=None, help="Path to ground truth JSON file")
    cmp_parser.add_argument("--model", type=str, default=None, help="Root LLM model identifier")
    cmp_parser.add_argument("--no-failover", action="store_true", help="Disable fallback models on error")

    # Subcommand: report
    report_parser = subparsers.add_parser("report", help="Generate concise summary report from a log file")
    report_parser.add_argument("log_file", type=str, help="Path to the audit JSONL log file")

    # Subcommand: eval
    eval_parser = subparsers.add_parser("eval", help="Evaluate findings against ground truth")
    eval_parser.add_argument("target_file", type=str, help="Path to findings JSON or audit JSONL log file")
    eval_parser.add_argument("ground_truth", type=str, help="Path to ground truth JSON file")
    eval_parser.add_argument("--tolerance", type=int, default=3, help="Line number match tolerance (default: 3)")
    eval_parser.add_argument("--repo", type=str, default=None, help="Repository root path for evidence verification")

    # Subcommand: generate-benchmark
    gen_parser = subparsers.add_parser("generate-benchmark", help="Generate synthetic benchmark repositories")
    gen_parser.add_argument("output_dir", type=str, help="Directory to save generated repositories")
    gen_parser.add_argument("--sizes", type=int, nargs="+", default=[10, 50, 200, 1000], help="File counts")
    gen_parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")

    # Subcommand: experiment
    exp_parser = subparsers.add_parser("experiment", help="Run benchmark experiments matrix and log to results.csv")
    exp_parser.add_argument("config", type=str, help="Path to experiment YAML configuration file")
    exp_parser.add_argument("--pilot", action="store_true", help="Run small pilot (2 sizes: 10 & 50 files, 2 reps)")
    exp_parser.add_argument("--dry-run", action="store_true", help="Print experiment plan and estimated cost without executing")

    # Subcommand: dashboard
    dash_parser = subparsers.add_parser("dashboard", help="Launch the Streamlit inspection dashboard")
    dash_parser.add_argument("--port", type=int, default=8501, help="Port to run Streamlit on (default: 8501)")

    args = parser.parse_args()

    if args.command == "dashboard":
        import subprocess
        app_file = Path(__file__).parent / "dashboard" / "app.py"
        print(f"Launching Streamlit dashboard on port {args.port}...")
        cmd = [sys.executable, "-m", "streamlit", "run", str(app_file), "--server.port", str(args.port)]
        try:
            subprocess.run(cmd, check=True)
        except KeyboardInterrupt:
            print("\nDashboard closed.")
        return

    if args.command == "experiment":
        cfg = ExperimentConfig.from_yaml(args.config)
        if args.pilot:
            cfg.repo_sizes = [10, 50]
            cfg.repetitions = 2
        print(f"Loaded experiment configuration from {args.config}")
        print(f"Methods:     {cfg.methods}")
        print(f"Repo sizes:  {cfg.repo_sizes}")
        print(f"Repetitions: {cfg.repetitions}")
        print(f"Max Cost:    ${cfg.max_cost_usd:.2f}")

        # Estimate cost
        # Based on average tokens per run from baseline benchmarks:
        # rlm: ~12k tokens ($0.0025)
        # long_context: ~2k-10k tokens ($0.0010)
        # per_file: ~3k-15k tokens ($0.0020)
        # agent: ~25k tokens ($0.0050)
        # bandit: 0 tokens ($0.0000)
        # Average per run across methods: ~$0.002
        total_runs = len(cfg.methods) * len(cfg.repo_sizes) * cfg.repetitions
        est_cost_min = round(total_runs * 0.0015, 4)
        est_cost_max = round(total_runs * 0.0050, 4)
        print(f"Total planned runs: {total_runs}")
        print(f"Estimated total cost: ~${est_cost_min:.4f} - ${est_cost_max:.4f} USD")

        csv_path = run_experiment(cfg, dry_run=args.dry_run)
        print(f"\nExperiment execution complete. Results saved to: {csv_path}")
        return

    if args.command == "generate-benchmark":
        out_base = Path(args.output_dir).resolve()
        for size in args.sizes:
            repo_dir, gt = generate_benchmark_repo(out_base, target_file_count=size, seed=args.seed)
            print(f"Generated benchmark repository ({size} files): {repo_dir} (Ground truth items: {len(gt)})")
        return

    if args.command == "report":
        report_log(Path(args.log_file).resolve())
        return

    if args.command == "eval":
        handle_eval(
            target_file=Path(args.target_file).resolve(),
            ground_truth_file=Path(args.ground_truth).resolve(),
            tolerance=args.tolerance,
            repo_arg=args.repo,
        )
        return

    if args.command == "compare-methods":
        repo = Path(args.repo_path).resolve()
        gt = Path(args.ground_truth).resolve() if args.ground_truth else None
        compare_all_methods(repo_path=repo, ground_truth_file=gt, root_model=args.model, no_failover=args.no_failover)
        return

    if args.command == "audit":
        repo = Path(args.repo_path).resolve()
        if not repo.exists():
            print(f"Error: Repository path does not exist: {args.repo_path}", file=sys.stderr)
            sys.exit(1)

        print(f"Starting [{args.method.upper()}] audit on {repo}")
        findings = audit_repo(
            method=args.method,
            repo_path=repo,
            root_model=args.model,
            max_iters=args.max_iters,
            timeout=args.timeout,
            no_failover=args.no_failover,
        )

        if args.json:
            print(json.dumps(findings, indent=2))
            return

        print("\n" + "=" * 60)
        print(f"AUDIT FINDINGS ({args.method.upper()})")
        print("=" * 60)
        if not findings:
            print("No findings reported.")
        else:
            for idx, f in enumerate(findings, 1):
                print(f"Finding #{idx}:")
                print(f"  File:     {f.get('file', 'unknown')}:{f.get('line', '?')}")
                print(f"  Category: {f.get('category', 'unknown').upper()}")
                print(f"  Severity: {f.get('severity', 'unknown').upper()}")
                print(f"  Evidence: {f.get('evidence', '')}")
                print("-" * 60)

        # Stricter evaluation if ground truth exists in repo
        gt_file = repo / "toy_repo_ground_truth.json"
        if gt_file.exists():
            try:
                with gt_file.open("r", encoding="utf-8") as f:
                    gt_data = json.load(f)
                res = evaluate_findings(findings, gt_data, repo_path=repo, line_tolerance=3, run_id=f"audit_{args.method}_{repo.name}")
                save_evaluation_result(res)
                print_evaluation_summary(res)
            except Exception as exc:
                print(f"Warning: Failed to run ground truth evaluation: {exc}")


if __name__ == "__main__":
    main()
