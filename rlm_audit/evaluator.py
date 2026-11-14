"""Stricter evaluator for matching RLM audit findings against ground truth.

Features:
- Matching on file, category, and line number with configurable tolerance (default +-3 lines).
- Evidence verification against repo files near the target line.
- Precision, Recall, and F1 score computation.
- Classification of findings into True Positives (TP), False Positives (FP), and Misses (FN).
- Deduplication handling.
- Persistence to results/<run_id>.json.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any


@dataclass
class FindingVerdict:
    finding: dict[str, Any]
    verdict: str  # "TP" | "FP"
    evidence_verified: bool
    matched_ground_truth: dict[str, Any] | None = None
    reason: str = ""


@dataclass
class EvaluationResult:
    run_id: str
    repo: str
    models: dict[str, Any]
    metrics: dict[str, float | int]
    per_finding_verdicts: list[FindingVerdict]
    misses: list[dict[str, Any]]
    cost: float = 0.0
    tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "repo": self.repo,
            "models": self.models,
            "metrics": self.metrics,
            "per_finding_verdicts": [asdict(v) for v in self.per_finding_verdicts],
            "misses": self.misses,
            "cost": self.cost,
            "tokens": self.tokens,
        }


def _normalize_filename(path_str: str) -> str:
    """Normalize file path to filename or relative path without leading slashes."""
    p = Path(path_str)
    return p.name.lower()


def _clean_text(text: str) -> str:
    """Strip whitespace and punctuation for fuzzy token matching."""
    return re.sub(r"[\s\"'\\`=;:,()\[\]{}]+", " ", text).strip().lower()


def verify_evidence(
    repo_path: Path | None,
    file_path: str,
    line_number: int,
    evidence: str,
    window: int = 5,
) -> bool:
    """Check if the quoted evidence actually appears in the file near line_number.

    Args:
        repo_path: Path to repository root.
        file_path: File path from finding.
        line_number: 1-indexed target line number.
        evidence: Quoted code or snippet text.
        window: Number of lines before and after to search.

    Returns:
        True if evidence is verified, False otherwise.
    """
    if not repo_path or not evidence:
        return False

    clean_evidence = _clean_text(evidence)
    if not clean_evidence:
        return False

    # Extract substantive tokens (ignore tiny 1-character tokens)
    evidence_tokens = [tok for tok in clean_evidence.split() if len(tok) > 2]
    if not evidence_tokens:
        evidence_tokens = clean_evidence.split()

    target_file = None
    for candidate in [repo_path / file_path, repo_path / Path(file_path).name]:
        if candidate.is_file():
            target_file = candidate
            break

    if not target_file:
        # Search repo for file with matching name
        found_files = list(repo_path.rglob(Path(file_path).name))
        if found_files and found_files[0].is_file():
            target_file = found_files[0]

    if not target_file or not target_file.is_file():
        return False

    try:
        lines = target_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False

    # Search window around target line
    start_idx = max(0, line_number - 1 - window)
    end_idx = min(len(lines), line_number - 1 + window + 1)
    window_content = "\n".join(lines[start_idx:end_idx])
    clean_window = _clean_text(window_content)

    # Check candidate code snippets from evidence
    candidates_to_check = [clean_evidence]

    # Split on colon or period to isolate code fragment from descriptive explanation
    for sep in [":", " - ", " -- ", "."]:
        if sep in evidence:
            part = _clean_text(evidence.split(sep)[0])
            if part and len(part) > 5:
                candidates_to_check.append(part)

    # Check quoted snippets (e.g. `code` or "code")
    for q_match in re.findall(r"[`\"']([^`\"']{4,})[`\"']", evidence):
        q_clean = _clean_text(q_match)
        if q_clean:
            candidates_to_check.append(q_clean)

    for cand in candidates_to_check:
        if cand in clean_window:
            return True

    # Check if majority of substantive tokens exist in window
    if evidence_tokens:
        matched_tokens = sum(1 for tok in evidence_tokens if tok in clean_window)
        if matched_tokens / len(evidence_tokens) >= 0.7:
            return True

    return False


def evaluate_findings(
    findings: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    repo_path: Path | None = None,
    line_tolerance: int = 3,
    run_id: str = "eval_run",
    models: dict[str, Any] | None = None,
    cost: float = 0.0,
    tokens: int = 0,
) -> EvaluationResult:
    """Evaluate audit findings against ground truth with line tolerance and evidence verification."""
    unmatched_gt_indices = set(range(len(ground_truth)))
    verdicts: list[FindingVerdict] = []
    claimed_gt_by_finding: set[int] = set()

    for finding in findings:
        f_file = _normalize_filename(str(finding.get("file", "")))
        f_cat = str(finding.get("category", "")).strip().lower()
        f_line = int(finding.get("line", 0)) if str(finding.get("line", "")).isdigit() else 0
        evidence_text = str(finding.get("evidence", ""))

        # Verify evidence
        is_verified = verify_evidence(
            repo_path=repo_path,
            file_path=str(finding.get("file", "")),
            line_number=f_line,
            evidence=evidence_text,
        )

        matched_gt_idx = None
        rejection_reason = "No matching ground truth item found"

        # Search ground truth candidates
        for idx in range(len(ground_truth)):
            gt = ground_truth[idx]
            gt_file = _normalize_filename(str(gt.get("file", "")))
            gt_cat = str(gt.get("category", "")).strip().lower()
            gt_line = int(gt.get("line", 0)) if str(gt.get("line", "")).isdigit() else 0

            # Match criteria: file + category + line tolerance
            if f_file == gt_file:
                if f_cat == gt_cat:
                    if abs(f_line - gt_line) <= line_tolerance:
                        if idx in claimed_gt_by_finding:
                            rejection_reason = f"Duplicate finding: ground truth #{idx+1} was already claimed"
                        else:
                            matched_gt_idx = idx
                            break
                    else:
                        rejection_reason = f"Line {f_line} outside tolerance (expected {gt_line} ±{line_tolerance})"
                else:
                    rejection_reason = f"Category mismatch: '{f_cat}' != '{gt_cat}'"

        if matched_gt_idx is not None:
            claimed_gt_by_finding.add(matched_gt_idx)
            unmatched_gt_indices.discard(matched_gt_idx)
            verdicts.append(FindingVerdict(
                finding=finding,
                verdict="TP",
                evidence_verified=is_verified,
                matched_ground_truth=ground_truth[matched_gt_idx],
                reason="Matched ground truth item within tolerance",
            ))
        else:
            verdicts.append(FindingVerdict(
                finding=finding,
                verdict="FP",
                evidence_verified=is_verified,
                matched_ground_truth=None,
                reason=rejection_reason,
            ))

    tp_count = sum(1 for v in verdicts if v.verdict == "TP")
    fp_count = sum(1 for v in verdicts if v.verdict == "FP")
    fn_count = len(unmatched_gt_indices)
    misses = [ground_truth[idx] for idx in sorted(unmatched_gt_indices)]

    precision = round(tp_count / (tp_count + fp_count), 4) if (tp_count + fp_count) > 0 else 0.0
    recall = round(tp_count / (tp_count + fn_count), 4) if (tp_count + fn_count) > 0 else 0.0
    f1 = round(2 * (precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0

    metrics = {
        "true_positives": tp_count,
        "false_positives": fp_count,
        "false_negatives": fn_count,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ground_truth_total": len(ground_truth),
        "findings_total": len(findings),
        "verified_evidence_count": sum(1 for v in verdicts if v.evidence_verified),
    }

    return EvaluationResult(
        run_id=run_id,
        repo=str(repo_path) if repo_path else "unknown",
        models=models or {},
        metrics=metrics,
        per_finding_verdicts=verdicts,
        misses=misses,
        cost=cost,
        tokens=tokens,
    )


def save_evaluation_result(result: EvaluationResult, output_dir: Path | str = "results") -> Path:
    """Save evaluation result as JSON to results/<run_id>.json."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{result.run_id}.json"
    out_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return out_path
