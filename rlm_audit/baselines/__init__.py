"""Baseline code auditing methods."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rlm_audit.baselines.agent import run_agent
from rlm_audit.baselines.bandit_runner import run_bandit
from rlm_audit.baselines.long_context import run_long_context
from rlm_audit.baselines.per_file import run_per_file
from rlm_audit.loop import run_rlm


def audit_repo(
    method: str,
    repo_path: str | Path,
    root_model: str | None = None,
    max_iters: int = 15,
    timeout: float = 30.0,
    no_failover: bool = False,
    run_id: str | None = None,
    log_dir: str | Path = "logs",
) -> list[dict[str, Any]]:
    """Audit a repository using the specified method.

    Supported methods: 'rlm', 'long_context', 'per_file', 'agent', 'bandit'.
    """
    m = method.strip().lower()
    if m == "rlm":
        return run_rlm(
            task="Inspect the codebase and find all security vulnerabilities, dead code, and inconsistent APIs.",
            repo_path=repo_path,
            root_model=root_model,
            max_iters=max_iters,
            timeout=timeout,
            log_dir=log_dir,
            run_id=run_id,
            no_failover=no_failover,
        )
    if m == "long_context":
        return run_long_context(
            repo_path=repo_path,
            root_model=root_model,
            log_dir=log_dir,
            run_id=run_id,
            no_failover=no_failover,
        )
    if m == "per_file":
        return run_per_file(
            repo_path=repo_path,
            root_model=root_model,
            log_dir=log_dir,
            run_id=run_id,
            no_failover=no_failover,
        )
    if m == "agent":
        return run_agent(
            repo_path=repo_path,
            root_model=root_model,
            max_iters=max_iters,
            timeout=timeout,
            log_dir=log_dir,
            run_id=run_id,
            no_failover=no_failover,
        )
    if m == "bandit":
        return run_bandit(
            repo_path=repo_path,
            log_dir=log_dir,
            run_id=run_id,
        )

    raise ValueError(f"Unknown audit method: '{method}'. Choose from: rlm, long_context, per_file, agent, bandit.")
