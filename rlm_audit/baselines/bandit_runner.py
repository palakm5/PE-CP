"""Bandit baseline: runs Bandit static analysis and standardizes findings."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from rlm_audit.logging_utils import AuditLogger


def run_bandit(
    repo_path: str | Path,
    log_dir: str | Path = "logs",
    run_id: str | None = None,
) -> list[dict[str, Any]]:
    """Run Bandit static security analyzer on the repository and convert findings."""
    repo = Path(repo_path).resolve()
    if not repo.is_dir():
        raise NotADirectoryError(f"Repository not found: {repo_path}")

    logger = AuditLogger(log_dir=log_dir, run_id=run_id or f"run_bandit_{repo.name}")
    start_time = time.perf_counter()

    findings: list[dict[str, Any]] = []
    error_message: str | None = None
    exec_status = "ok"

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "bandit", "-r", str(repo), "-f", "json"],
            capture_output=True,
            text=True,
            timeout=60.0,
        )
        # Bandit exits with 1 if issues found, 0 if no issues, 2+ on error
        raw_output = proc.stdout.strip()

        # Extract JSON from stdout
        if "{" in raw_output and "}" in raw_output:
            json_start = raw_output.find("{")
            json_end = raw_output.rfind("}") + 1
            json_str = raw_output[json_start:json_end]
            data = json.loads(json_str)

            for issue in data.get("results", []):
                raw_file = issue.get("filename", "")
                try:
                    rel_file = str(Path(raw_file).resolve().relative_to(repo))
                except ValueError:
                    rel_file = Path(raw_file).name

                sev = str(issue.get("issue_severity", "medium")).lower()
                issue_text = issue.get("issue_text", "")
                test_name = issue.get("test_name", "")
                evidence = f"{issue_text} ({test_name})"

                findings.append({
                    "file": rel_file,
                    "line": int(issue.get("line_number", 1)),
                    "category": "security",
                    "severity": sev,
                    "evidence": evidence,
                })
        elif proc.returncode > 1:
            exec_status = "error"
            error_message = proc.stderr.strip() or f"Bandit exited with code {proc.returncode}"

    except Exception as exc:
        exec_status = "error"
        error_message = str(exc)

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    logger.log_step(
        iteration=1,
        model_requested="bandit",
        model_served="bandit",
        latency_ms=latency_ms,
        tokens_in=0,
        tokens_out=0,
        code_extracted=False,
        exec_status=exec_status,
        output_truncated=False,
        error_message=error_message,
        stdout=f"Bandit found {len(findings)} issues",
        is_final=True,
        final_findings=findings,
    )

    logger.log_summary(
        final_status="final_called" if exec_status == "ok" else "crashed",
        findings_count=len(findings),
        total_iterations=1,
        model_served="bandit",
        model_requested="bandit",
    )

    return findings
