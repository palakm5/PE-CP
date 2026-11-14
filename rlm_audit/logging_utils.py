"""Audit logging utilities to persist RLM execution history to JSONL."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


class AuditLogger:
    """Logs iterations, model responses, code, and execution results to JSONL."""

    def __init__(self, log_dir: str | Path = "logs") -> None:
        self.log_dir = Path(log_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.log_path = self.log_dir / f"audit_{timestamp}.jsonl"

    def log_step(
        self,
        iteration: int,
        messages: list[dict[str, str]],
        model_response: str,
        extracted_code: str | None,
        stdout: str | None,
        stderr: str | None,
        exit_code: int | None,
        timed_out: bool,
        is_final: bool,
        final_findings: Any | None = None,
    ) -> None:
        """Append an execution step record to the JSONL log file."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "iteration": iteration,
            "messages_count": len(messages),
            "model_response": model_response,
            "extracted_code": extracted_code,
            "execution": {
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": exit_code,
                "timed_out": timed_out,
            },
            "is_final": is_final,
            "final_findings": final_findings,
        }

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
