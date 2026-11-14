"""Root RLM loop: orchestrates model conversation, code execution, and history."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from rlm_audit.llm import LLMResponse, call as call_llm
from rlm_audit.logging_utils import AuditLogger
from rlm_audit.prompts import SYSTEM_PROMPT, build_initial_prompt
from rlm_audit.sandbox import run_code


def extract_python_code(text: str) -> str | None:
    """Extract code from the first ```python ... ``` block in the response."""
    pattern = r"```(?:python|py)?\s*\n(.*?)```"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def run_rlm(
    task: str,
    repo_path: str | Path,
    root_model: str | None = None,
    max_iters: int = 15,
    timeout: float = 30.0,
    max_output_chars: int = 4000,
    log_dir: str | Path = "logs",
    run_id: str | None = None,
    no_failover: bool = False,
) -> list[dict[str, Any]]:
    """Execute the Recursive Language Model audit loop.

    Args:
        task: Description of the audit task.
        repo_path: Path to the target repository.
        root_model: LLM model identifier.
        max_iters: Maximum exploration iterations before terminating.
        timeout: Subprocess execution timeout in seconds per step.
        max_output_chars: Maximum output characters returned to LLM per step.
        log_dir: Path to directory for JSONL audit logs.
        run_id: Optional explicit run identifier.
        no_failover: If True, disables model fallback candidates.

    Returns:
        List of findings submitted via final().
    """
    repo = Path(repo_path).resolve()
    if not repo.is_dir():
        raise NotADirectoryError(f"Target repository not found: {repo_path}")

    logger = AuditLogger(log_dir=log_dir, run_id=run_id)
    budget_state_file = logger.log_dir / f"{logger.run_id}_budget.json"
    budget_state_file.write_text(json.dumps({"sub_call_count": 0, "total_tokens": 0}), encoding="utf-8")

    last_model_served = root_model or "default"
    last_model_requested = root_model or "default"

    # Initialize messages with system prompt and metadata prompt
    initial_user_prompt = build_initial_prompt(task, repo)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": initial_user_prompt},
    ]

    try:
        for iteration in range(1, max_iters + 1):
            print(f"--- [RLM Iteration {iteration}/{max_iters}] (Run ID: {logger.run_id}) ---")
            resp = call_llm(root_model, messages, no_failover=no_failover)

            # Handle either LLMResponse or raw string (backwards compatibility)
            if isinstance(resp, LLMResponse):
                model_response = resp.content
                model_requested = resp.model_requested
                model_served = resp.model_served
                latency_ms = resp.latency_ms
                tokens_in = resp.tokens_in
                tokens_out = resp.tokens_out
                failovers = resp.failovers
            else:
                model_response = str(resp)
                model_requested = root_model or "unknown"
                model_served = root_model or "unknown"
                latency_ms = 0.0
                tokens_in = sum(len(m.get("content", "")) // 4 for m in messages)
                tokens_out = len(model_response) // 4
                failovers = []

            last_model_served = model_served
            last_model_requested = model_requested

            messages.append({"role": "assistant", "content": model_response})
            code = extract_python_code(model_response)

            current_call_id = f"call_{logger.run_id}_{iteration}"

            if not code:
                # Model did not supply a python code block
                msg = (
                    "No ```python ``` block detected in your response. "
                    "Please output executable Python code inside a ```python ``` block "
                    "to explore the repository, or call final(findings) when finished."
                )
                messages.append({"role": "user", "content": msg})
                logger.log_step(
                    iteration=iteration,
                    model_requested=model_requested,
                    model_served=model_served,
                    latency_ms=latency_ms,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    code_extracted=False,
                    exec_status="error",
                    output_truncated=False,
                    error_message="No ```python ``` block found in model response.",
                    failovers=failovers,
                    extracted_code=None,
                    stdout=None,
                    stderr=None,
                    exit_code=None,
                    is_final=False,
                )
                continue

            # Execute extracted Python code in sandbox with sub_query context
            result = run_code(
                code=code,
                repo_path=repo,
                timeout=timeout,
                max_output_chars=max_output_chars,
                parent_call_id=current_call_id,
                run_id=logger.run_id,
                iteration=iteration,
                log_path=logger.log_path,
                budget_state_file=budget_state_file,
            )

            logger.log_step(
                iteration=iteration,
                model_requested=model_requested,
                model_served=model_served,
                latency_ms=latency_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                code_extracted=True,
                exec_status=result.exec_status,
                output_truncated=result.output_truncated,
                error_message=result.error_message,
                failovers=failovers,
                extracted_code=code,
                stdout=result.stdout,
                stderr=result.stderr,
                exit_code=result.exit_code,
                is_final=result.is_final,
                final_findings=result.final_output,
            )

            if result.is_final:
                raw_findings = result.final_output
                findings: list[dict[str, Any]] = raw_findings if isinstance(raw_findings, list) else [{"raw_final_output": raw_findings}]
                logger.log_summary(
                    final_status="final_called",
                    findings_count=len(findings),
                    total_iterations=iteration,
                    model_served=last_model_served,
                    model_requested=last_model_requested,
                )
                return findings

            # Feedback sandbox output into conversation history
            output_feedback = (
                f"Execution output (exit code {result.exit_code}):\n"
                f"{result.combined_output if result.combined_output.strip() else '(No output produced)'}"
            )
            messages.append({"role": "user", "content": output_feedback})

        print(f"Warning: RLM audit reached max iterations ({max_iters}) without calling final().")
        logger.log_summary(
            final_status="max_iters",
            findings_count=0,
            total_iterations=max_iters,
            model_served=last_model_served,
            model_requested=last_model_requested,
        )
        return []

    except Exception as exc:
        final_status = "budget_exceeded" if "Budget exceeded" in str(exc) else "crashed"
        logger.log_summary(
            final_status=final_status,
            findings_count=0,
            total_iterations=iteration if "iteration" in locals() else 0,
            model_served=last_model_served,
            model_requested=last_model_requested,
        )
        raise exc
    finally:
        if budget_state_file.exists():
            try:
                budget_state_file.unlink()
            except OSError:
                pass
