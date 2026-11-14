"""Formatting and utility helpers."""

from datetime import datetime, timezone


def format_timestamp() -> str:
    """Return formatted current UTC timestamp."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def truncate_string(s: str, length: int = 50) -> str:
    """Truncate long string with ellipsis."""
    return s if len(s) <= length else s[:length] + "..."
