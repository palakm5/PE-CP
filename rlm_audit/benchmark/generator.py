"""Deterministic scalable benchmark repository generator."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import random
from typing import Any

from rlm_audit.benchmark.templates import get_clean_module_code, get_planted_bug_modules


# The primary benchmark ground-truth targets (3 single-file, 3 cross-file)
PRIMARY_GROUND_TRUTH_BUGS = {
    "hardcoded_secret",
    "sql_injection",
    "unused_function",
    "signature_mismatch",
    "skipped_validation",
    "inconsistent_return_type",
}


def generate_benchmark_repo(
    output_dir: Path | str,
    target_file_count: int = 50,
    seed: int = 42,
) -> tuple[Path, list[dict[str, Any]]]:
    """Generate a deterministic synthetic repository with planted bugs and padding code.

    Args:
        output_dir: Directory where the generated repository folder will be created.
        target_file_count: Total number of Python files (e.g. 10, 50, 200, 1000).
        seed: Random seed for deterministic generation.

    Returns:
        (repo_directory_path, ground_truth_list)
    """
    if target_file_count < 10:
        raise ValueError(f"target_file_count must be at least 10, got {target_file_count}")

    rng = random.Random(seed)
    base_out = Path(output_dir).resolve()
    repo_name = f"benchmark_repo_{target_file_count}files_seed{seed}"
    repo_dir = base_out / repo_name
    repo_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect planted bug modules
    bug_definitions = get_planted_bug_modules()
    planted_count = len(bug_definitions)
    padding_needed = target_file_count - planted_count

    # 2. Generate clean padding modules
    padding_files: list[tuple[str, str]] = []
    for i in range(padding_needed):
        fname, code = get_clean_module_code(i)
        padding_files.append((fname, code))

    # 3. Combine and deterministically place modules
    all_files_map: dict[str, str] = {}

    for b in bug_definitions:
        all_files_map[b["filename"]] = b["code"]

    for fname, code in padding_files:
        all_files_map[fname] = code

    # Write all files to repository and validate syntax with ast.parse
    for fname, code in all_files_map.items():
        file_path = repo_dir / fname
        file_path.write_text(code, encoding="utf-8")
        try:
            ast.parse(code, filename=fname)
        except SyntaxError as syn_err:
            raise ValueError(f"Generated file '{fname}' failed ast.parse syntax check: {syn_err}")

    # 4. Construct ground_truth.json by locating exact line numbers of planted markers
    ground_truth: list[dict[str, Any]] = []

    for b in bug_definitions:
        bug_type = b["bug_type"]
        if bug_type not in PRIMARY_GROUND_TRUTH_BUGS:
            continue

        fname = b["filename"]
        marker = b["bug_line_marker"]
        file_lines = (repo_dir / fname).read_text(encoding="utf-8").splitlines()

        matched_line_num = None
        for line_idx, line_str in enumerate(file_lines, start=1):
            if marker in line_str:
                matched_line_num = line_idx
                break

        if matched_line_num is None:
            raise RuntimeError(f"Marker '{marker}' could not be located in generated file '{fname}'")

        ground_truth.append({
            "file": fname,
            "line": matched_line_num,
            "category": b["category"],
            "severity": b["severity"],
            "bug_type": bug_type,
            "scope": b["scope"],
            "evidence": marker,
        })

    # Sort ground truth deterministically by file and line
    ground_truth.sort(key=lambda item: (item["file"], item["line"]))

    # Save ground_truth.json in repository root
    gt_file = repo_dir / "ground_truth.json"
    gt_file.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")

    return repo_dir, ground_truth
