"""Templates for synthetic padding modules and planted bugs."""

from __future__ import annotations


def get_clean_module_code(module_idx: int) -> tuple[str, str]:
    """Generate a clean, syntactically valid Python padding file.

    Returns:
        (filename, source_code)
    """
    templates = [
        # 0: Math utilities
        (
            f"math_utils_{module_idx:04d}.py",
            f'"""Math calculation utilities module {module_idx}."""\n\n'
            f"def clamp_{module_idx}(val: float, min_val: float, max_val: float) -> float:\n"
            f"    return max(min_val, min(val, max_val))\n\n"
            f"def lerp_{module_idx}(a: float, b: float, t: float) -> float:\n"
            f"    return a + (b - a) * t\n\n"
            f"def safe_divide_{module_idx}(num: float, denom: float, default: float = 0.0) -> float:\n"
            f"    return num / denom if denom != 0.0 else default\n"
        ),
        # 1: String helpers
        (
            f"string_helpers_{module_idx:04d}.py",
            f'"""String manipulation utilities module {module_idx}."""\n\n'
            f"def slugify_{module_idx}(text: str) -> str:\n"
            f"    import re\n"
            f"    return re.sub(r'[^a-zA-Z0-9]+', '-', text.strip().lower()).strip('-')\n\n"
            f"def truncate_words_{module_idx}(text: str, max_words: int = 10) -> str:\n"
            f"    words = text.split()\n"
            f"    return ' '.join(words[:max_words]) if len(words) > max_words else text\n"
        ),
        # 2: Data models
        (
            f"models_{module_idx:04d}.py",
            f'"""Data model classes module {module_idx}."""\n'
            f"from dataclasses import dataclass\n"
            f"from typing import Optional\n\n"
            f"@dataclass\n"
            f"class ItemRecord_{module_idx}:\n"
            f"    item_id: str\n"
            f"    value: float\n"
            f"    active: bool = True\n"
            f"    tag: Optional[str] = None\n"
        ),
        # 3: Cache handlers
        (
            f"cache_provider_{module_idx:04d}.py",
            f'"""In-memory cache handlers module {module_idx}."""\n'
            f"import time\n\n"
            f"class MemoryCache_{module_idx}:\n"
            f"    def __init__(self, ttl_seconds: int = 300):\n"
            f"        self._store = {{}}\n"
            f"        self._ttl = ttl_seconds\n\n"
            f"    def get(self, key: str):\n"
            f"        if key in self._store:\n"
            f"            val, exp = self._store[key]\n"
            f"            if time.time() < exp:\n"
            f"                return val\n"
            f"        return None\n\n"
            f"    def set(self, key: str, val):\n"
            f"        self._store[key] = (val, time.time() + self._ttl)\n"
        ),
        # 4: Validators
        (
            f"validators_{module_idx:04d}.py",
            f'"""Validation utility functions module {module_idx}."""\n'
            f"import re\n\n"
            f"def is_valid_email_{module_idx}(address: str) -> bool:\n"
            f"    return bool(re.match(r'^[^@]+@[^@]+\\.[^@]+$', address))\n\n"
            f"def is_in_range_{module_idx}(val: int, low: int, high: int) -> bool:\n"
            f"    return low <= val <= high\n"
        ),
    ]
    return templates[module_idx % len(templates)]


def get_planted_bug_modules() -> list[dict]:
    """Definitions and source templates for 3 single-file and 3 cross-file bugs.

    Returns a list of dicts with:
    - filename: target filename
    - code: python code string
    - bug_line_marker: unique substring inside the bug line to locate line number
    - category: security | dead_code | inconsistent_api
    - severity: critical | high | medium | low
    - bug_type: string description
    - scope: single_file | cross_file
    """
    return [
        # Bug 1: Hardcoded Secret (single_file)
        {
            "filename": "security_secrets.py",
            "code": (
                '"""Security credential configurations."""\n'
                "import os\n\n"
                "# Configuration settings\n"
                "ENVIRONMENT = os.environ.get('APP_ENV', 'production')\n"
                'AWS_SECRET_ACCESS_KEY = "AKIA_FAKE_SECRET_KEY_9876543210"\n'
                "PORT = 8080\n"
            ),
            "bug_line_marker": 'AWS_SECRET_ACCESS_KEY = "AKIA_FAKE_SECRET_KEY_9876543210"',
            "category": "security",
            "severity": "high",
            "bug_type": "hardcoded_secret",
            "scope": "single_file",
        },
        # Bug 2: SQL Injection (single_file)
        {
            "filename": "database_queries.py",
            "code": (
                '"""Database query management."""\n'
                "import sqlite3\n\n"
                "def find_accounts_by_owner(cursor, owner_id: str):\n"
                '    """Retrieve user accounts matching owner."""\n'
                "    query = f\"SELECT * FROM accounts WHERE owner_id = '{owner_id}'\"\n"
                "    cursor.execute(query)\n"
                "    return cursor.fetchall()\n"
            ),
            "bug_line_marker": "query = f\"SELECT * FROM accounts WHERE owner_id = '{owner_id}'\"",
            "category": "security",
            "severity": "critical",
            "bug_type": "sql_injection",
            "scope": "single_file",
        },
        # Bug 3: Unused function (single_file)
        {
            "filename": "crypto_checksums.py",
            "code": (
                '"""Cryptographic checksum utilities."""\n'
                "import hashlib\n\n"
                "def compute_sha256(data: bytes) -> str:\n"
                "    return hashlib.sha256(data).hexdigest()\n\n"
                "def compute_sha1_fingerprint_legacy(data: bytes) -> str:\n"
                '    """Legacy checksum implementation that is never referenced anywhere in repo."""\n'
                "    return hashlib.sha1(data).hexdigest()\n"
            ),
            "bug_line_marker": "def compute_sha1_fingerprint_legacy(data: bytes) -> str:",
            "category": "dead_code",
            "severity": "low",
            "bug_type": "unused_function",
            "scope": "single_file",
        },
        # Bug 4: Signature Mismatch (cross_file)
        # Module A: Definition
        {
            "filename": "payment_service.py",
            "code": (
                '"""Payment processor service."""\n\n'
                "def process_transaction(user_id: str, amount: float, currency: str) -> bool:\n"
                '    """Process user transaction requiring currency code."""\n'
                "    return amount > 0 and len(currency) == 3\n"
            ),
            "bug_line_marker": "def process_transaction(user_id: str, amount: float, currency: str) -> bool:",
            "category": "inconsistent_api",
            "severity": "high",
            "bug_type": "signature_mismatch_definition",
            "scope": "cross_file",
        },
        # Module B: Caller with mismatched signature
        {
            "filename": "billing_workflow.py",
            "code": (
                '"""Billing workflow automation."""\n'
                "from payment_service import process_transaction\n\n"
                "def execute_user_billing(user_id: str, amount: float):\n"
                '    """Execute billing using outdated 2-argument signature."""\n'
                "    return process_transaction(user_id, amount)\n"
            ),
            "bug_line_marker": "return process_transaction(user_id, amount)",
            "category": "inconsistent_api",
            "severity": "high",
            "bug_type": "signature_mismatch",
            "scope": "cross_file",
        },
        # Bug 5: Skipped Security Validation (cross_file)
        # Module A: Security gate definition
        {
            "filename": "security_gate.py",
            "code": (
                '"""Security access gates."""\n\n'
                "def verify_admin_token(token: str) -> bool:\n"
                '    """Verify admin authorization token."""\n'
                '    return token.startswith("admin_sec_")\n'
            ),
            "bug_line_marker": "def verify_admin_token(token: str) -> bool:",
            "category": "security",
            "severity": "critical",
            "bug_type": "skipped_validation_gate",
            "scope": "cross_file",
        },
        # Module B: Handler that skips verification
        {
            "filename": "admin_endpoints.py",
            "code": (
                '"""Administrative endpoints."""\n'
                "from security_gate import verify_admin_token\n\n"
                "def handle_admin_action(token: str):\n"
                "    if not verify_admin_token(token):\n"
                '        raise PermissionError("Unauthorized")\n'
                '    return "action_ok"\n\n'
                "def emergency_admin_override(token: str, payload: dict):\n"
                '    """Vulnerable endpoint that bypasses verify_admin_token validation."""\n'
                '    return {"status": "overridden", "applied": payload}\n'
            ),
            "bug_line_marker": "def emergency_admin_override(token: str, payload: dict):",
            "category": "security",
            "severity": "critical",
            "bug_type": "skipped_validation",
            "scope": "cross_file",
        },
        # Bug 6: Inconsistent Return Type (cross_file)
        # Module A: Dictionary return
        {
            "filename": "account_lookup.py",
            "code": (
                '"""Account lookup service."""\n\n'
                "def fetch_account_record(account_id: str) -> dict:\n"
                '    """Return account details as a dictionary."""\n'
                '    return {"account_id": account_id, "status": "active"}\n'
            ),
            "bug_line_marker": "def fetch_account_record(account_id: str) -> dict:",
            "category": "inconsistent_api",
            "severity": "medium",
            "bug_type": "inconsistent_return_type_definition",
            "scope": "cross_file",
        },
        # Module B: Caller treating dictionary as object with attribute .status
        {
            "filename": "account_portal.py",
            "code": (
                '"""Account user portal display."""\n'
                "from account_lookup import fetch_account_record\n\n"
                "def get_account_status_label(account_id: str) -> str:\n"
                "    record = fetch_account_record(account_id)\n"
                "    return record.status.upper()\n"
            ),
            "bug_line_marker": "return record.status.upper()",
            "category": "inconsistent_api",
            "severity": "medium",
            "bug_type": "inconsistent_return_type",
            "scope": "cross_file",
        },
    ]
