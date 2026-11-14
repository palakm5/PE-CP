"""Subprocess execution sandbox for model-generated Python code.

Runs model-generated Python code in an isolated subprocess with strict:
- Execution timeout (default 30s)
- Temporary working directory isolation (no writes to repo root)
- Captured stdout and stderr
- Output length truncation

# TODO: Docker / container isolation for production environments.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


@dataclass
class SandboxResult:
    """Outcome of running model-generated code in the sandbox."""
    stdout: str
    stderr: str
    combined_output: str
    exit_code: int
    timed_out: bool
    is_final: bool
    exec_status: str  # "ok" | "error" | "timeout"
    output_truncated: bool
    error_message: str | None = None
    final_output: Any | None = None


def truncate_output(text: str, max_chars: int) -> str:
    """Truncate text if it exceeds max_chars, appending a truncation notice."""
    if len(text) <= max_chars:
        return text
    excess = len(text) - max_chars
    return text[:max_chars] + f"\n\n[... Output truncated: {excess} additional characters omitted ...]"


def run_code(
    code: str,
    repo_path: str | Path,
    timeout: float = 30.0,
    max_output_chars: int = 4000,
    parent_call_id: str | None = None,
    run_id: str | None = None,
    iteration: int = 1,
    log_path: Path | None = None,
    budget_state_file: Path | None = None,
    enable_sub_query: bool = True,
) -> SandboxResult:
    """Execute model Python code in a sandboxed subprocess.

    Args:
        code: The Python code string to run.
        repo_path: Absolute or relative path to the repository being audited.
        timeout: Maximum execution time in seconds.
        max_output_chars: Maximum character limit for returned output.
        parent_call_id: Optional ID of the root LLM call that produced this code.
        run_id: Optional audit run ID.
        iteration: Current iteration number.
        log_path: Path to the JSONL log file for logging sub-calls.
        budget_state_file: Path to shared budget state tracking file.

    Returns:
        SandboxResult with output, exit status, and final findings if submitted.
    """
    resolved_repo = Path(repo_path).resolve()
    if not resolved_repo.is_dir():
        raise NotADirectoryError(f"Repository path is not a directory: {repo_path}")

    # TODO: Docker / container isolation for production
    with tempfile.TemporaryDirectory() as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        code_file = temp_dir / "snippet.py"
        code_file.write_text(code, encoding="utf-8")

        final_json_file = temp_dir / "final_result.json"

        # Harness script injects env helpers into builtins and executes snippet
        sub_query_line = "builtins.sub_query = rlm_env.sub_query\n" if enable_sub_query else ""
        harness_file = temp_dir / "harness.py"
        harness_code = (
            "import sys\n"
            "import os\n"
            "import builtins\n"
            "import rlm_audit.env as rlm_env\n\n"
            "rlm_env.set_repo_root(os.environ['RLM_REPO_ROOT'])\n"
            "rlm_env.set_final_output_file(os.environ['RLM_FINAL_OUTPUT_FILE'])\n\n"
            "builtins.list_files = rlm_env.list_files\n"
            "builtins.read_file = rlm_env.read_file\n"
            "builtins.grep = rlm_env.grep\n"
            + sub_query_line
            + "builtins.final = rlm_env.final\n\n"
            "with open(sys.argv[1], 'r', encoding='utf-8') as f:\n"
            "    user_src = f.read()\n\n"
            "compiled = compile(user_src, sys.argv[1], 'exec')\n"
            "exec(compiled, {'__name__': '__main__', '__builtins__': builtins})\n"
        )
        harness_file.write_text(harness_code, encoding="utf-8")

        env = os.environ.copy()
        env["RLM_REPO_ROOT"] = str(resolved_repo)
        env["RLM_FINAL_OUTPUT_FILE"] = str(final_json_file)
        env["PYTHONUNBUFFERED"] = "1"
        if parent_call_id:
            env["RLM_PARENT_CALL_ID"] = parent_call_id
        if run_id:
            env["RLM_RUN_ID"] = run_id
        env["RLM_ITERATION"] = str(iteration)
        if log_path:
            env["RLM_LOG_PATH"] = str(log_path)
        if budget_state_file:
            env["RLM_BUDGET_STATE_FILE"] = str(budget_state_file)

        try:
            proc = subprocess.run(
                [sys.executable, str(harness_file), str(code_file)],
                cwd=str(temp_dir),  # Working directory is the temporary folder
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            stdout = proc.stdout
            stderr = proc.stderr
            exit_code = proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or "" if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", "replace") if exc.stdout else "")
            stderr = exc.stderr or "" if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", "replace") if exc.stderr else "")
            stdout += f"\n[Execution timed out after {timeout}s]"
            exit_code = -1
            timed_out = True

        # Combine stdout and stderr
        combined = stdout
        if stderr:
            if combined:
                combined += "\n" + stderr
            else:
                combined = stderr

        was_truncated = len(combined) > max_output_chars
        truncated_text = truncate_output(combined, max_chars=max_output_chars)

        if timed_out:
            exec_status = "timeout"
            error_message = f"Execution timed out after {timeout}s"
        elif exit_code != 0:
            exec_status = "error"
            error_message = stderr.strip() or f"Process exited with code {exit_code}"
        else:
            exec_status = "ok"
            error_message = None

        # Check if final() was called and persisted output
        is_final = False
        final_output = None
        if final_json_file.exists():
            try:
                with final_json_file.open("r", encoding="utf-8") as f:
                    final_output = json.load(f)
                is_final = True
            except Exception:
                pass

        return SandboxResult(
            stdout=stdout,
            stderr=stderr,
            combined_output=truncated_text,
            exit_code=exit_code,
            timed_out=timed_out,
            is_final=is_final,
            exec_status=exec_status,
            output_truncated=was_truncated,
            error_message=error_message,
            final_output=final_output,
        )
