"""Per-file baseline: audits each repository file independently without cross-file context."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from rlm_audit.baselines.long_context import _extract_json_findings
from rlm_audit.env import list_files, read_file, set_repo_root
from rlm_audit.llm import LLMResponse, call as call_llm
from rlm_audit.logging_utils import AuditLogger


def run_per_file(
    repo_path: str | Path,
    root_model: str | None = None,
    log_dir: str | Path = "logs",
    run_id: str | None = None,
    no_failover: bool = False,
) -> list[dict[str, Any]]:
    """Run per-file baseline audit independently on every Python file."""
    repo = Path(repo_path).resolve()
    set_repo_root(repo)

    logger = AuditLogger(log_dir=log_dir, run_id=run_id or f"run_per_file_{repo.name}")

    files = [f for f in list_files() if f.endswith(".py")]
    merged_findings: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, int]] = set()

    last_model_served = root_model or "default"
    last_model_requested = root_model or "default"

    try:
        for idx, fpath in enumerate(files, 1):
            try:
                content = read_file(fpath)
            except Exception:
                continue

            prompt = (
                f"You are auditing the single file '{fpath}' in isolation.\n"
                "Find any:\n"
                "1. Security vulnerabilities\n"
                "2. Dead code (unused functions or variables within this file)\n"
                "3. Inconsistent APIs\n\n"
                f"File content ({fpath}):\n```python\n{content}\n```\n\n"
                "Output your findings as a strict JSON array conforming to:\n"
                "```json\n"
                "[\n"
                "  {\n"
                f"    \"file\": \"{fpath}\",\n"
                "    \"line\": <int>,\n"
                "    \"category\": \"security\" | \"dead_code\" | \"inconsistent_api\",\n"
                "    \"severity\": \"critical\" | \"high\" | \"medium\" | \"low\",\n"
                "    \"evidence\": \"Brief description and quote\"\n"
                "  }\n"
                "]\n"
                "```\n"
            )

            messages = [
                {"role": "system", "content": "You are a code auditor. Respond ONLY with the requested JSON array."},
                {"role": "user", "content": prompt},
            ]

            resp = call_llm(root_model, messages, no_failover=no_failover)

            resp_content = resp.content if isinstance(resp, LLMResponse) else str(resp)
            model_served = resp.model_served if isinstance(resp, LLMResponse) else (root_model or "default")
            model_requested = resp.model_requested if isinstance(resp, LLMResponse) else (root_model or "default")
            latency_ms = resp.latency_ms if isinstance(resp, LLMResponse) else 0.0
            tokens_in = resp.tokens_in if isinstance(resp, LLMResponse) else len(prompt) // 4
            tokens_out = resp.tokens_out if isinstance(resp, LLMResponse) else len(resp_content) // 4
            failovers = resp.failovers if isinstance(resp, LLMResponse) else []

            last_model_served = model_served
            last_model_requested = model_requested

            file_findings = _extract_json_findings(resp_content)

            # Deduplicate findings
            for item in file_findings:
                item_file = item.get("file", fpath)
                item_cat = str(item.get("category", "")).lower()
                item_line = int(item.get("line", 0)) if str(item.get("line", "")).isdigit() else 0
                key = (item_file, item_cat, item_line)
                if key not in seen_keys:
                    seen_keys.add(key)
                    merged_findings.append(item)

            logger.log_step(
                iteration=idx,
                model_requested=model_requested,
                model_served=model_served,
                latency_ms=latency_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                code_extracted=False,
                exec_status="ok",
                output_truncated=False,
                error_message=None,
                failovers=failovers,
                stdout=f"Audited file: {fpath} (Found: {len(file_findings)})",
                is_final=(idx == len(files)),
                final_findings=merged_findings if idx == len(files) else None,
            )

        logger.log_summary(
            final_status="final_called",
            findings_count=len(merged_findings),
            total_iterations=len(files),
            model_served=last_model_served,
            model_requested=last_model_requested,
        )
        return merged_findings

    except Exception as exc:
        logger.log_summary(
            final_status="crashed",
            findings_count=len(merged_findings),
            total_iterations=len(files),
            model_served=last_model_served,
            model_requested=last_model_requested,
        )
        raise exc
