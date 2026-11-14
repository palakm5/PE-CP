"""Audit logging utilities to persist RLM execution history to JSONL with observability."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any
import uuid

from rlm_audit.pricing import estimate_cost


# Regex patterns matching common LLM API keys
_KEY_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9_-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"AIza[0-9A-Za-z-_]{35}"),
]


def redact_api_keys(data: Any) -> Any:
    """Recursively scrub known API keys and common API key patterns from data."""
    # Collect all explicit key values present in current environment
    active_keys: set[str] = set()
    for env_var in ["GROQ_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"]:
        val = os.environ.get(env_var)
        if val and len(val.strip()) > 6:
            active_keys.add(val.strip())

    def _scrub_str(text: str) -> str:
        for k in active_keys:
            if k in text:
                text = text.replace(k, "[REDACTED_API_KEY]")
        for pattern in _KEY_PATTERNS:
            text = pattern.sub("[REDACTED_API_KEY]", text)
        return text

    if isinstance(data, str):
        return _scrub_str(data)
    if isinstance(data, dict):
        return {_scrub_str(str(k)): redact_api_keys(v) for k, v in data.items()}
    if isinstance(data, list):
        return [redact_api_keys(v) for v in data]
    return data


class AuditLogger:
    """Logs model calls, execution results, failovers, and summaries to JSONL."""

    def __init__(self, log_dir: str | Path = "logs", run_id: str | None = None) -> None:
        self.log_dir = Path(log_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_id = run_id or f"run_{timestamp_str}_{uuid.uuid4().hex[:8]}"
        self.log_path = self.log_dir / f"{self.run_id}.jsonl"

        # Running metrics
        self.total_tokens_in: int = 0
        self.total_tokens_out: int = 0
        self.total_cost: float = 0.0
        self.call_count: int = 0
        self.failover_events: list[dict[str, str]] = []

    def log_step(
        self,
        iteration: int,
        model_requested: str,
        model_served: str,
        latency_ms: float,
        tokens_in: int,
        tokens_out: int,
        code_extracted: bool,
        exec_status: str,  # "ok" | "error" | "timeout" | "skipped"
        output_truncated: bool,
        error_message: str | None,
        failovers: list[dict[str, str]] | None = None,
        role: str = "root",
        parent_call_id: str | None = None,
        extracted_code: str | None = None,
        stdout: str | None = None,
        stderr: str | None = None,
        exit_code: int | None = None,
        is_final: bool = False,
        final_findings: Any | None = None,
    ) -> dict[str, Any]:
        """Log an execution step / model call record."""
        self.call_count += 1
        call_id = f"call_{self.run_id}_{self.call_count}"

        cost = estimate_cost(model_served, tokens_in, tokens_out)
        self.total_tokens_in += tokens_in
        self.total_tokens_out += tokens_out
        self.total_cost = round(self.total_cost + cost, 8)

        if failovers:
            self.failover_events.extend(failovers)

        record: dict[str, Any] = {
            "record_type": "iteration_step",
            "run_id": self.run_id,
            "call_id": call_id,
            "parent_call_id": parent_call_id,
            "iteration": iteration,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "role": role,
            "model_requested": model_requested,
            "model_served": model_served,
            "latency_ms": latency_ms,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "estimated_cost": cost,
            "code_extracted": code_extracted,
            "exec_status": exec_status,
            "output_truncated": output_truncated,
            "error_message": error_message,
            "failovers": failovers or [],
            "extracted_code": extracted_code,
            "execution": {
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": exit_code,
            },
            "is_final": is_final,
            "final_findings": final_findings,
        }

        sanitized = redact_api_keys(record)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(sanitized) + "\n")

        return sanitized

    def log_summary(
        self,
        final_status: str,  # "final_called" | "max_iters" | "budget_exceeded" | "crashed"
        findings_count: int,
        total_iterations: int,
        model_served: str = "unknown",
        model_requested: str = "unknown",
    ) -> dict[str, Any]:
        """Log the run-end summary record."""
        total_tokens = self.total_tokens_in + self.total_tokens_out
        summary_record: dict[str, Any] = {
            "record_type": "run_summary",
            "run_id": self.run_id,
            "call_id": None,
            "parent_call_id": None,
            "iteration": total_iterations,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "role": "summary",
            "model_requested": model_requested,
            "model_served": model_served,
            "latency_ms": 0.0,
            "tokens_in": self.total_tokens_in,
            "tokens_out": self.total_tokens_out,
            "total_tokens": total_tokens,
            "estimated_cost": round(self.total_cost, 8),
            "final_status": final_status,
            "findings_count": findings_count,
            "failovers_count": len(self.failover_events),
            "failover_events": self.failover_events,
        }

        sanitized = redact_api_keys(summary_record)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(sanitized) + "\n")

        return sanitized
