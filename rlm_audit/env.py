"""Environment helpers for the RLM code exploration REPL.

Exposes read-only helper functions:
- list_files(pattern="*")
- read_file(path, start=0, end=None)
- grep(regex, pattern="*")
- final(answer)

Enforces strict path containment within the repository root.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

# Global context for the running environment
_REPO_ROOT: Path | None = None
_FINAL_OUTPUT_FILE: Path | None = None
_FINAL_RESULT: Any = None


def set_repo_root(repo_root: str | Path) -> None:
    """Set the active repository root path for the current process."""
    global _REPO_ROOT
    path = Path(repo_root).resolve()
    if not path.is_dir():
        raise NotADirectoryError(f"Repository root does not exist or is not a directory: {repo_root}")
    _REPO_ROOT = path


def get_repo_root() -> Path:
    """Return the active repository root path."""
    global _REPO_ROOT
    if _REPO_ROOT is not None:
        return _REPO_ROOT
    env_root = os.environ.get("RLM_REPO_ROOT")
    if env_root:
        _REPO_ROOT = Path(env_root).resolve()
        return _REPO_ROOT
    raise RuntimeError("Repository root is not set. Call set_repo_root() or set RLM_REPO_ROOT.")


def set_final_output_file(output_file: str | Path | None) -> None:
    """Set the IPC destination file where final() persists the answer."""
    global _FINAL_OUTPUT_FILE
    _FINAL_OUTPUT_FILE = Path(output_file).resolve() if output_file else None


def _resolve_safe_path(target_path: str | Path) -> Path:
    """Resolve a path and ensure it does not escape the repository root.

    Raises PermissionError if path resolves outside the repository root.
    """
    root = get_repo_root()
    raw = Path(target_path)
    if raw.is_absolute():
        resolved = raw.resolve()
    else:
        resolved = (root / raw).resolve()

    try:
        resolved.relative_to(root)
    except ValueError:
        raise PermissionError(f"Access denied: Path '{target_path}' resolves outside repository root '{root}'.")

    return resolved


def list_files(pattern: str = "*") -> list[str]:
    """List files in the repository matching glob pattern, relative to repository root.

    Hidden files (starting with '.') are excluded unless explicitly matched.
    """
    root = get_repo_root()
    matches: list[str] = []

    for item in root.glob(pattern):
        # Skip if outside root or hidden directories like .git
        if any(part.startswith(".") for part in item.relative_to(root).parts):
            continue
        if item.is_file():
            matches.append(str(item.relative_to(root)))

    # Also support recursive glob if pattern contains '**' or search in all subdirs
    if not pattern.startswith("**/") and "/" not in pattern:
        for item in root.rglob(pattern):
            if any(part.startswith(".") for part in item.relative_to(root).parts):
                continue
            if item.is_file():
                rel = str(item.relative_to(root))
                if rel not in matches:
                    matches.append(rel)

    return sorted(matches)


def read_file(path: str, start: int = 0, end: int | None = None) -> str:
    """Read contents of a file within the repository.

    Args:
        path: Relative or absolute path inside the repository.
        start: 0-indexed line start.
        end: 0-indexed line end (exclusive, or None for end of file).

    Returns:
        The sliced file content as a string.
    """
    safe_path = _resolve_safe_path(path)
    if not safe_path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    with safe_path.open("r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    selected_lines = lines[start:end]
    return "".join(selected_lines)


def grep(regex: str, pattern: str = "*") -> list[dict[str, Any]]:
    """Search for a regex across repository files matching pattern.

    Returns a list of dicts with file, line (1-indexed), and matched line text.
    """
    root = get_repo_root()
    compiled = re.compile(regex)
    findings: list[dict[str, Any]] = []

    files = list_files(pattern)
    for rel_path in files:
        safe_path = root / rel_path
        try:
            with safe_path.open("r", encoding="utf-8", errors="replace") as f:
                for line_num, line in enumerate(f, start=1):
                    if compiled.search(line):
                        findings.append({
                            "file": rel_path,
                            "line": line_num,
                            "text": line.rstrip("\r\n"),
                        })
        except OSError:
            continue

    return findings


def final(answer: Any) -> None:
    """Submit the final audit answer and record it to output destination."""
    global _FINAL_RESULT, _FINAL_OUTPUT_FILE
    _FINAL_RESULT = answer

    # Determine destination file from global or env variable
    dest = _FINAL_OUTPUT_FILE
    if dest is None:
        env_dest = os.environ.get("RLM_FINAL_OUTPUT_FILE")
        if env_dest:
            dest = Path(env_dest).resolve()

    if dest:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as f:
            json.dump(answer, f, indent=2)

    # Print sentinel so runner can also detect final() if file IPC is not used
    print("__RLM_FINAL_OUTPUT__")
    print(json.dumps(answer))
