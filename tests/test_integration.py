"""End-to-end integration test of the RLM loop against toy_repo."""

from pathlib import Path
from unittest.mock import patch

from rlm_audit.loop import run_rlm


def test_toy_repo_audit_simulation(tmp_path: Path):
    """Simulate an LLM exploring toy_repo using the REPL tools and submitting findings."""
    toy_repo_dir = Path(__file__).resolve().parent.parent / "toy_repo"

    # Step 1: Model inspects files and greps for API keys and queries
    turn_1 = (
        "I will list all files and search for sensitive keywords like 'secret', 'key', and SQL queries.\n"
        "```python\n"
        "files = list_files()\n"
        "print('Files:', files)\n"
        "secrets = grep('SECRET_API_KEY|api_key|password', pattern='*.py')\n"
        "print('Secrets:', secrets)\n"
        "sql = grep('SELECT.*WHERE', pattern='*.py')\n"
        "print('SQL:', sql)\n"
        "```"
    )

    # Step 2: Model reads utils.py to look for dead code / unused functions
    turn_2 = (
        "I see auth.py has a hardcoded SECRET_API_KEY, and db.py has an SQL query with string formatting.\n"
        "Now let me read utils.py to check for dead or unused code.\n"
        "```python\n"
        "utils_code = read_file('utils.py')\n"
        "print(utils_code)\n"
        "# Check if legacy_crc32_checksum is referenced across any files\n"
        "refs = grep('legacy_crc32_checksum')\n"
        "print('Refs to legacy_crc32_checksum:', refs)\n"
        "```"
    )

    # Step 3: Model calls final() with the 3 findings
    turn_3 = (
        "All 3 issues have been verified. I will now submit the findings via final().\n"
        "```python\n"
        "findings = [\n"
        "    {\n"
        "        'file': 'auth.py',\n"
        "        'line': 7,\n"
        "        'category': 'security',\n"
        "        'severity': 'high',\n"
        "        'evidence': 'SECRET_API_KEY = \"sk-live-9f8234a1b0c9e7821034f55a1234abcd\"'\n"
        "    },\n"
        "    {\n"
        "        'file': 'db.py',\n"
        "        'line': 16,\n"
        "        'category': 'security',\n"
        "        'severity': 'critical',\n"
        "        'evidence': 'query = f\"SELECT id, username, email, password_hash FROM users WHERE username = \\'{username}\\'\"'\n"
        "    },\n"
        "    {\n"
        "        'file': 'utils.py',\n"
        "        'line': 11,\n"
        "        'category': 'dead_code',\n"
        "        'severity': 'low',\n"
        "        'evidence': 'legacy_crc32_checksum function defined but never invoked in repo'\n"
        "    }\n"
        "]\n"
        "final(findings)\n"
        "```"
    )

    with patch("rlm_audit.loop.call_llm", side_effect=[turn_1, turn_2, turn_3]):
        findings = run_rlm(
            task="Find all security vulnerabilities, dead code, and inconsistent APIs.",
            repo_path=toy_repo_dir,
            root_model="mock-auditor",
            max_iters=5,
            log_dir=tmp_path / "logs",
        )

    assert len(findings) == 3
    categories = {f["category"] for f in findings}
    assert "security" in categories
    assert "dead_code" in categories
