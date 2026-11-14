"""General utility functions."""

import binascii


def sanitize_input(value: str) -> str:
    """Strip whitespace and dangerous null bytes."""
    return value.strip().replace("\x00", "")


def legacy_crc32_checksum(data: str) -> int:
    """Planted Issue 3: Unused dead code function never called anywhere in the repo."""
    return binascii.crc32(data.encode())
