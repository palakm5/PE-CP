#!/usr/bin/env python3
"""Command-line interface for the RLM Code Auditor."""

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

from rlm_audit.loop import run_rlm


def compare_with_ground_truth(findings: list[dict], repo_path: Path) -> None:
    """Compare discovered findings against toy_repo_ground_truth.json if present."""
    ground_truth_file = repo_path / "toy_repo_ground_truth.json"
    if not ground_truth_file.exists():
        return

    try:
        with ground_truth_file.open("r", encoding="utf-8") as f:
            ground_truth = json.load(f)
    except Exception as exc:
        print(f"Warning: Failed to read ground truth file: {exc}")
        return

    print("\n" + "=" * 60)
    print("GROUND TRUTH EVALUATION")
    print("=" * 60)

    found_count = 0
    total_truth = len(ground_truth)

    for item in ground_truth:
        target_file = item.get("file")
        target_category = item.get("category")
        matched = False

        for f in findings:
            f_file = f.get("file", "")
            if (target_file in f_file or f_file in target_file) and (
                f.get("category", "").lower() == target_category.lower()
            ):
                matched = True
                break

        status = "✅ FOUND" if matched else "❌ MISSED"
        if matched:
            found_count += 1
        print(f"[{status}] File: {target_file} | Category: {target_category} | Severity: {item.get('severity')}")
        print(f"         Expected: {item.get('evidence')[:80]}...")

    print(f"\nRecall Score: {found_count}/{total_truth} ({found_count / total_truth * 100:.1f}%)")
    print("=" * 60)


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


def main() -> None:
    parser = argparse.ArgumentParser(description="RLM-based Code Auditor")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: audit
    audit_parser = subparsers.add_parser("audit", help="Audit a repository for security and code issues")
    audit_parser.add_argument("repo_path", type=str, help="Path to repository to audit")
    audit_parser.add_argument("--model", type=str, default=None, help="Root LLM model identifier")
    audit_parser.add_argument("--max-iters", type=int, default=15, help="Maximum RLM iterations (default: 15)")
    audit_parser.add_argument("--timeout", type=float, default=30.0, help="Per-execution timeout in seconds")
    audit_parser.add_argument(
        "--task",
        type=str,
        default="Inspect the codebase and find all security vulnerabilities, dead code, and inconsistent APIs.",
        help="Custom audit task description",
    )
    audit_parser.add_argument("--no-failover", action="store_true", help="Disable fallback models on error")
    audit_parser.add_argument("--json", action="store_true", help="Output only raw JSON findings")

    # Subcommand: report
    report_parser = subparsers.add_parser("report", help="Generate concise summary report from a log file")
    report_parser.add_argument("log_file", type=str, help="Path to the audit JSONL log file")

    args = parser.parse_args()

    if args.command == "report":
        report_log(Path(args.log_file).resolve())
        return

    if args.command == "audit":
        repo = Path(args.repo_path).resolve()
        if not repo.exists():
            print(f"Error: Repository path does not exist: {args.repo_path}", file=sys.stderr)
            sys.exit(1)

        print(f"Starting RLM Code Audit on {repo} (Max iterations: {args.max_iters})")
        findings = run_rlm(
            task=args.task,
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
        print("AUDIT FINDINGS")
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

        compare_with_ground_truth(findings, repo)


if __name__ == "__main__":
    main()
