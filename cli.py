#!/usr/bin/env python3
"""Command-line interface for the RLM Code Auditor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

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
            # Match basename or full path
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


def main() -> None:
    parser = argparse.ArgumentParser(description="RLM-based Code Auditor")
    subparsers = parser.add_subparsers(dest="command", required=True)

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
    audit_parser.add_argument("--json", action="store_true", help="Output only raw JSON findings")

    args = parser.parse_args()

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
