"""Root RLM loop: orchestrates model conversation, code execution, and history."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from rlm_audit.llm import call as call_llm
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

    Returns:
        List of findings submitted via final().
    """
    repo = Path(repo_path).resolve()
    if not repo.is_dir():
        raise NotADirectoryError(f"Target repository not found: {repo_path}")

    logger = AuditLogger(log_dir=log_dir)

    # Initialize messages with system prompt and metadata prompt
    initial_user_prompt = build_initial_prompt(task, repo)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": initial_user_prompt},
    ]

    for iteration in range(1, max_iters + 1):
        print(f"--- [RLM Iteration {iteration}/{max_iters}] ---")
        model_response = call_llm(root_model, messages)
        messages.append({"role": "assistant", "content": model_response})

        code = extract_python_code(model_response)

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
                messages=messages,
                model_response=model_response,
                extracted_code=None,
                stdout=None,
                stderr=None,
                exit_code=None,
                timed_out=False,
                is_final=False,
            )
            continue

        # Execute extracted Python code in sandbox
        result = run_code(
            code=code,
            repo_path=repo,
            timeout=timeout,
            max_output_chars=max_output_chars,
        )

        logger.log_step(
            iteration=iteration,
            messages=messages,
            model_response=model_response,
            extracted_code=code,
            stdout=result.stdout,
            stderr=result.stderr,
            exit_code=result.exit_code,
            timed_out=result.timed_out,
            is_final=result.is_final,
            final_findings=result.final_output,
        )

        if result.is_final:
            findings = result.final_output
            if isinstance(findings, list):
                return findings
            return [{"raw_final_output": findings}]

        # Feedback sandbox output into conversation history
        output_feedback = (
            f"Execution output (exit code {result.exit_code}):\n"
            f"{result.combined_output if result.combined_output.strip() else '(No output produced)'}"
        )
        messages.append({"role": "user", "content": output_feedback})

    print(f"Warning: RLM audit reached max iterations ({max_iters}) without calling final().")
    return []
