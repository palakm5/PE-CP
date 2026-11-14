# RLM Code Auditor

An autonomous code auditor based on **Recursive Language Models (RLMs, arXiv:2512.24601)**.

Instead of pasting entire repositories into an LLM prompt, an RLM treats the codebase as an external environment accessed via a Python REPL. The root LLM writes Python exploration code, the code executes inside an isolated sandbox, and the stdout/stderr output is fed back iteratively until the auditor calls `final()` with structured findings.

---

## Architecture Overview (Milestone 1)

- **Root Loop (`rlm_audit/loop.py`)**: Computes initial repo metadata (file tree, file count, sizes), prompts the root LLM, extracts Python exploration blocks, executes them in the sandbox, and records full interaction traces in JSONL.
- **Sandboxed REPL (`rlm_audit/sandbox.py`)**: Runs model-generated Python code in an isolated subprocess with strict execution timeouts, stdout/stderr capture, output character truncation, and working-directory containment.
- **Environment Helpers (`rlm_audit/env.py`)**: Read-only helper functions available to the LLM:
  - `list_files(pattern="*")`: Lists files relative to the repo root.
  - `read_file(path, start=0, end=None)`: Reads lines within a file with slicing support.
  - `grep(regex, pattern="*")`: Searches for regex patterns across files.
  - `final(answer)`: Submits final structured findings and terminates the audit.
  - *Path containment*: Strict path resolution prevents model code from escaping the repository root.
- **Provider-Agnostic LLM Wrapper (`rlm_audit/llm.py`)**: Supports Groq (default), OpenAI, and Google Gemini, with automatic fallback discovery across active models.
- **Safety Prompts (`rlm_audit/prompts.py`)**: Enforces that repository contents are treated strictly as untrusted data (mitigating prompt injection) and sets up the exploration framework.
- **Ground Truth Evaluation (`toy_repo/`)**: A test repository containing planted security flaws (hardcoded secret, SQL injection) and dead code to evaluate auditor recall.

---

## Installation

### Prerequisites
- Python 3.11+
- Virtual environment (recommended)

```bash
# Clone and enter directory
cd PE-CP

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Configuration

Copy the example environment configuration and supply your API key:

```bash
cp .env.example .env
```

Edit `.env`:
```env
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_actual_key_here
```

*(Alternatively, you can export `GROQ_API_KEY` directly in your shell session.)*

---

## Running the Toy Audit

To audit the bundled toy repository and compare findings against ground truth:

```bash
python3 cli.py audit toy_repo
```

### Optional Flags
- `--model <name>`: Specify an explicit model (defaults to active Groq models such as `llama-3.3-70b-versatile` or `llama-3.1-8b-instant`).
- `--max-iters <N>`: Maximum exploration turns (default: 15).
- `--timeout <seconds>`: Sandbox execution timeout per turn (default: 30.0s).
- `--json`: Output raw JSON findings.

---

## Running Tests

Run the full unit and integration test suite:

```bash
pytest -v
```
