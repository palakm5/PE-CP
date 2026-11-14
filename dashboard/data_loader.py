"""Data loader and preprocessing utilities for the Streamlit audit dashboard."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
import re
from typing import Any

from rlm_audit.logging_utils import redact_api_keys


def safe_escape(text: Any) -> str:
    """Escape text as safe plain text to prevent XSS or markdown injection."""
    if text is None:
        return ""
    return html.escape(str(text))


def get_repo_snippet(
    repo_path: Path | str | None,
    file_path: str,
    target_line: int,
    context_lines: int = 5,
) -> tuple[str, int, int]:
    """Retrieve code snippet around target_line with bounds checking.

    Returns:
        (snippet_text, start_line, end_line)
    """
    if not repo_path or not file_path:
        return "", 0, 0

    base_dir = Path(repo_path).resolve()
    target_file = (base_dir / file_path).resolve()

    # Path traversal check
    if not str(target_file).startswith(str(base_dir)) or not target_file.is_file():
        return "", 0, 0

    try:
        lines = target_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return "", 0, 0

    total_lines = len(lines)
    if total_lines == 0:
        return "", 0, 0

    target = max(1, min(target_line, total_lines))
    start_line = max(1, target - context_lines)
    end_line = min(total_lines, target + context_lines)

    snippet_lines = []
    for idx in range(start_line, end_line + 1):
        prefix = "-> " if idx == target else "   "
        line_num_str = f"{idx:>4}"
        content = lines[idx - 1]
        snippet_lines.append(f"{prefix}{line_num_str} | {content}")

    return "\n".join(snippet_lines), start_line, end_line


def load_all_runs(
    log_dirs: list[str | Path] | None = None,
    results_dir: str | Path = "results",
) -> list[dict[str, Any]]:
    """Discover and parse all audit runs from logs and results directories."""
    search_dirs = [Path(d).resolve() for d in (log_dirs or ["logs", "experiments/logs"])]
    res_dir = Path(results_dir).resolve()

    runs_map: dict[str, dict[str, Any]] = {}

    # 1. Parse JSONL logs
    for ldir in search_dirs:
        if not ldir.exists():
            continue
        for log_file in ldir.glob("*.jsonl"):
            run_id = log_file.stem
            run_info: dict[str, Any] = {
                "run_id": run_id,
                "repo": "unknown",
                "method": "rlm",
                "model_requested": "unknown",
                "model_served": "unknown",
                "status": "in_progress",
                "tokens": 0,
                "cost": 0.0,
                "latency_s": 0.0,
                "iterations": 0,
                "findings_count": 0,
                "failovers_count": 0,
                "precision": None,
                "recall": None,
                "f1": None,
                "log_file": str(log_file),
                "has_summary": False,
            }

            # Infer method from filename if standard naming
            lower_name = log_file.name.lower()
            for m in ["rlm", "long_context", "per_file", "agent", "bandit"]:
                if f"_{m}_" in lower_name or lower_name.startswith(f"{m}_") or lower_name.startswith(f"run_{m}_"):
                    run_info["method"] = m
                    break

            try:
                with log_file.open("r", encoding="utf-8") as f:
                    for line_idx, line in enumerate(f):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        rec_type = record.get("record_type")
                        if rec_type == "run_summary":
                            run_info["has_summary"] = True
                            run_info["status"] = record.get("final_status", run_info["status"])
                            run_info["tokens"] = record.get("total_tokens", run_info["tokens"])
                            run_info["cost"] = record.get("estimated_cost", run_info["cost"])
                            run_info["iterations"] = record.get("iteration", run_info["iterations"])
                            run_info["findings_count"] = record.get("findings_count", run_info["findings_count"])
                            run_info["failovers_count"] = record.get("failovers_count", len(record.get("failover_events", [])))
                            run_info["model_requested"] = record.get("model_requested", run_info["model_requested"])
                            run_info["model_served"] = record.get("model_served", run_info["model_served"])
                        elif rec_type == "iteration_step":
                            run_info["iterations"] = max(run_info["iterations"], record.get("iteration", 0))
                            if not run_info["has_summary"]:
                                run_info["tokens"] += (record.get("tokens_in", 0) + record.get("tokens_out", 0))
                                run_info["cost"] += record.get("estimated_cost", 0.0)
                                run_info["model_requested"] = record.get("model_requested", run_info["model_requested"])
                                run_info["model_served"] = record.get("model_served", run_info["model_served"])
                                if record.get("is_final"):
                                    run_info["status"] = "final_called"
                                    run_info["findings_count"] = len(record.get("final_findings") or [])
            except Exception:
                continue

            runs_map[run_id] = run_info

    # 2. Enrich with results/*.json evaluation metrics if available
    if res_dir.exists():
        for res_file in res_dir.glob("*.json"):
            try:
                with res_file.open("r", encoding="utf-8") as f:
                    res_data = json.load(f)
            except Exception:
                continue

            run_id = res_data.get("run_id", res_file.stem)
            entry = runs_map.get(run_id)
            if not entry:
                entry = {
                    "run_id": run_id,
                    "repo": res_data.get("repo", "unknown"),
                    "method": "unknown",
                    "model_requested": res_data.get("models", {}).get("requested", "unknown"),
                    "model_served": res_data.get("models", {}).get("served", "unknown"),
                    "status": "evaluated",
                    "tokens": res_data.get("tokens", 0),
                    "cost": res_data.get("cost", 0.0),
                    "latency_s": 0.0,
                    "iterations": 0,
                    "findings_count": len(res_data.get("per_finding_verdicts", [])),
                    "failovers_count": 0,
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "log_file": None,
                    "has_summary": True,
                }
                runs_map[run_id] = entry

            entry["repo"] = res_data.get("repo", entry["repo"])
            metrics = res_data.get("metrics", {})
            entry["precision"] = metrics.get("precision")
            entry["recall"] = metrics.get("recall")
            entry["f1"] = metrics.get("f1")
            if "findings_total" in metrics:
                entry["findings_count"] = metrics["findings_total"]

    # Redact any accidental keys in metadata and sort by run_id
    run_list = [redact_api_keys(r) for r in runs_map.values()]
    run_list.sort(key=lambda x: str(x.get("run_id")), reverse=True)
    return run_list


def load_run_detail(
    run_id: str,
    log_dirs: list[str | Path] | None = None,
    results_dir: str | Path = "results",
) -> dict[str, Any]:
    """Load detailed execution trace, nested sub-calls, failovers, and evaluation data for a run."""
    search_dirs = [Path(d).resolve() for d in (log_dirs or ["logs", "experiments/logs"])]
    res_dir = Path(results_dir).resolve()

    detail: dict[str, Any] = {
        "run_id": run_id,
        "summary": {},
        "root_steps": [],
        "sub_calls_by_parent": {},
        "all_steps": [],
        "failovers": [],
        "findings": [],
        "evaluation": None,
    }

    # Locate JSONL log
    log_path: Path | None = None
    for ldir in search_dirs:
        candidate = ldir / f"{run_id}.jsonl"
        if candidate.exists():
            log_path = candidate
            break

    if log_path and log_path.exists():
        try:
            with log_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = redact_api_keys(json.loads(line))
                    except json.JSONDecodeError:
                        continue

                    rec_type = record.get("record_type")
                    if rec_type == "run_summary":
                        detail["summary"] = record
                        if record.get("failover_events"):
                            detail["failovers"].extend(record["failover_events"])
                    elif rec_type == "iteration_step":
                        detail["all_steps"].append(record)
                        if record.get("failovers"):
                            detail["failovers"].extend(record["failovers"])
                        if record.get("is_final") and record.get("final_findings"):
                            detail["findings"] = record["final_findings"]

                        p_id = record.get("parent_call_id")
                        if not p_id:
                            detail["root_steps"].append(record)
                        else:
                            if p_id not in detail["sub_calls_by_parent"]:
                                detail["sub_calls_by_parent"][p_id] = []
                            detail["sub_calls_by_parent"][p_id].append(record)
        except Exception:
            pass

    # Check for evaluation file
    eval_file = res_dir / f"{run_id}.json"
    if eval_file.exists():
        try:
            with eval_file.open("r", encoding="utf-8") as f:
                eval_data = redact_api_keys(json.load(f))
                detail["evaluation"] = eval_data
                if not detail["findings"]:
                    detail["findings"] = [
                        v.get("finding") for v in eval_data.get("per_finding_verdicts", [])
                        if v.get("finding")
                    ]
        except Exception:
            pass

    return detail
