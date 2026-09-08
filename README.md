# CodeGen-RL

**Autonomous Self-Improving Python Code Generator with Reinforcement Learning, Local Ollama SLM, and Headless Kaggle Cloud Retraining.**

[![Python Version](https://img.shields.io/badge/python-3.9%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Ollama-Qwen2.5--Coder%3A1.5b-orange)](https://ollama.com/)
[![Training](https://img.shields.io/badge/RL-DPO%20%2F%20LoRA-green)](https://github.com/huggingface/trl)
[![Cloud](https://img.shields.io/badge/Cloud-Headless%20Kaggle%20GPU-blueviolet)](https://www.kaggle.com/)
[![Tests](https://img.shields.io/badge/tests-15%20passed-brightgreen)](#running-tests)

---

## Executive Summary

**CodeGen-RL** is an end-to-end, locally hosted code-generation assistant designed to operate and continuously improve without manual oversight. It pairs a fast local Small Language Model (SLM) running via **Ollama** with a closed-loop execution sandbox and an autonomous **Reinforcement Learning (RL / DPO)** retraining engine.

Every user prompt is generated, compiled, safely executed in an isolated sandbox, and scored across AST syntax validity, execution correctness, assertion passing, and code quality. Once a configurable number of interactions accumulate (**default: $N=5$**), CodeGen-RL automatically packages the trajectories into preference pairs, dispatches a headless GPU training job to **Kaggle**, retrieves the fine-tuned LoRA adapter, and **hot-swaps the active model in Ollama**—all without interrupting application runtime.

---

## Key Features

- **100% Local Inference**: Runs locally on Windows using Ollama (`qwen2.5-coder:1.5b` or `3b`), ensuring privacy, low latency, and zero dependency on commercial cloud LLM APIs.
- **Isolated Subprocess Sandbox**: Validates AST syntax trees, strips markdown code blocks, and executes code in an isolated subprocess with strict execution timeouts (5.0s) to safely neutralize infinite loops and memory hogs.
- **Multi-Objective Reward Engine**: Scores code across 4 automated gates:
  - $R_{\text{syntax}}$: Valid AST parsing (+1.0) vs SyntaxError (-2.0)
  - $R_{\text{exec}}$: Clean exit code 0 (+2.0) vs runtime exception (-1.5) vs timeout (-2.5)
  - $R_{\text{test}}$: Unit test assertions passing ratio (up to +2.25)
  - $R_{\text{style}}$: PEP 8 formatting, docstring presence, and modular design (+0.5)
- **Autonomous 3-Attempt Self-Healing with History**: When initial code generation encounters an exception (e.g. `AssertionError` or missing standard library imports), CodeGen-RL automatically runs up to 3 iterative repair attempts (`CODEGEN_MAX_REPAIR_ATTEMPTS=3`), feeding cumulative error history and applying dynamic temperature scaling ($T=0.10 \to 0.25 \to 0.40$) to prevent repetitive failures.
- **Positive Exemplar Retraining Gate**: Cloud retraining is strictly gated on having at least one verified passing solution (`reward_score >= 1.0`, `execution_success = 1`) in the unretrained buffer. If all attempts fail, data collection continues without pushing ungrounded defect-only datasets to Kaggle.
- **Zero-Database Architecture**: Lightweight persistence using embedded SQLite + append-only JSONL (`data/feedback_buffer.db` and `.jsonl`). No PostgreSQL, MySQL, or Redis installation required.
- **Headless Kaggle GPU Retraining**: Pushes DPO preference batches to Kaggle via the Kaggle API, triggers automated GPU kernels (`T4 x2` / `P100`), polls status headlessly, and downloads trained LoRA adapters.
- **Continuous Model Hot-Swap**: Automatically compiles updated weights and reinforced domain rules into a fresh Ollama `Modelfile` and re-tags `code-generator-rl:latest` on the fly.
- **Self-Healing Diagnostics**: Equipped with `skills/self_healer` and internal diagnostic routines to automatically detect and repair UTF-8 BOM encoding corruptions, Ollama connection drops, and sandbox execution failures.

---

## System Workflow

```mermaid
flowchart LR
    A[User Prompt] --> B[Ollama Local SLM\nqwen2.5-coder]
    B --> C[Generated Python Code]
    C --> D[Subprocess Sandbox & AST]
    D --> E[Multi-Metric Reward Engine]
    E --> F[(Local SQLite Buffer)]
    F -->|Counter >= 5 and >= 1 Positive| G[Retraining Orchestrator]
    G -->|Kaggle API| H[Headless Kaggle GPU Kernel]
    H -->|DPO / LoRA| I[Download LoRA Adapter]
    I --> J[Compile Ollama Modelfile]
    J -->|Hot-Swap| B
```

---

## Quickstart Guide

### 1. Prerequisites
- **Python**: 3.9, 3.11, or 3.12 (managed via the Windows `py` launcher).
- **Ollama**: Download and install [Ollama for Windows](https://ollama.com/). Ensure Ollama is running in the background.
- **Kaggle API**: An active Kaggle account with your access token placed at `~/.kaggle/access_token` (or `~/.kaggle/kaggle.json`).

### 2. Environment Setup
Clone or navigate to the project directory:
```powershell
cd D:\code\ai-code-reviewer-rl
```

Set up the virtual environment and install dependencies:
```powershell
# Create virtual environment with Python 3.11
py -3.11 -m venv .venv

# Upgrade pip and install dependencies
.venv\Scripts\python.exe -m pip install -e .
```

### 3. Verify Ollama Model
Ensure the base SLM is pulled into Ollama:
```powershell
ollama pull qwen2.5-coder:1.5b
```

---

## Running the Application

### Mode A: Interactive Terminal CLI (Day-to-Day Use)
Launch the rich interactive interface:
```powershell
.venv\Scripts\python.exe -m app.cli
```

- Type your coding tasks into the `Prompt >` prompt.
- Watch live AST syntax validation, sandbox execution, assertion passing, and real-time reward breakdowns.
- The interface displays the live progress toward the next cloud retraining cycle (`k / 5 logged (X verified positive)`).
- On the 5th prompt, if at least one passing code solution is present in the buffer, the retraining cycle runs automatically.
- Once trained, the CLI automatically detects and routes future queries to `code-generator-rl:latest`.

### Mode B: Automated End-to-End Demonstration (Hands-Free)
Run a hands-free 5-prompt simulation that demonstrates the entire cycle from prompt ingestion to cloud retraining and model hot-swapping:
```powershell
# Fast simulation mode (local mock cloud execution in seconds):
.venv\Scripts\python.exe demo_e2e.py

# Live mode (dispatches headless GPU training to Kaggle cloud):
.venv\Scripts\python.exe demo_e2e.py --live
```

### Mode C: Single-Shot Command Line Query
```powershell
.venv\Scripts\python.exe -m app.cli --prompt "Write a python function to compute factorial with assert tests"
```

---

## Running Tests

Run the complete test suite across AST validation, execution timeouts, reward formulas, buffer persistence, positive exemplar gating, and end-to-end retraining:
```powershell
.venv\Scripts\pytest.exe -v
```

Output:
```text
tests/test_buffer_trigger.py::test_buffer_recording_and_threshold PASSED [  6%]
tests/test_buffer_trigger.py::test_buffer_checkpoint_lookup PASSED       [ 13%]
tests/test_buffer_trigger.py::test_buffer_failed_only_no_positive_pairs PASSED [ 20%]
tests/test_e2e.py::test_full_autonomous_loop PASSED                      [ 26%]
tests/test_kaggle_pipeline.py::test_mock_kaggle_pipeline PASSED          [ 33%]
tests/test_kaggle_pipeline.py::test_normalize_kernel_id PASSED           [ 40%]
tests/test_reward_engine.py::test_reward_for_perfect_code PASSED         [ 46%]
tests/test_reward_engine.py::test_reward_for_syntax_error PASSED         [ 53%]
tests/test_reward_engine.py::test_reward_for_timeout PASSED              [ 60%]
tests/test_sandbox.py::test_markdown_code_stripping PASSED               [ 66%]
tests/test_sandbox.py::test_syntax_validation_valid PASSED               [ 73%]
tests/test_sandbox.py::test_syntax_validation_invalid PASSED             [ 80%]
tests/test_sandbox.py::test_successful_execution PASSED                  [ 86%]
tests/test_sandbox.py::test_runtime_failure PASSED                       [ 93%]
tests/test_sandbox.py::test_infinite_loop_timeout PASSED                 [100%]

============================= 15 passed in 4.22s ==============================
```

---

## Configuration

All hyperparameters and operational thresholds are centralized in [`config/settings.py`](file:///D:/code/ai-code-reviewer-rl/config/settings.py). You can override them via environment variables or a `.env` file:

| Environment Variable | Default Value | Description |
|---|---|---|
| `CODEGEN_RETRAIN_THRESHOLD` | `5` | Number of user inputs before headless retraining is triggered. |
| `CODEGEN_MAX_REPAIR_ATTEMPTS` | `3` | Maximum number of iterative self-healing attempts when sandbox verification fails. |
| `CODEGEN_BASE_MODEL` | `qwen2.5-coder:1.5b` | Base SLM to pull and fine-tune. |
| `CODEGEN_ACTIVE_MODEL` | `qwen2.5-coder:1.5b` | Active model tag queried by the application (auto-switches to retrained model when available). |
| `CODEGEN_CUSTOM_MODEL_ALIAS`| `code-generator-rl:latest` | Model tag assigned to retrained revisions in Ollama. |
| `CODEGEN_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server API endpoint. |
| `CODEGEN_SANDBOX_TIMEOUT_SECONDS` | `5.0` | Maximum execution time allowed before killing subprocess. |
| `CODEGEN_MOCK_KAGGLE` | `false` | When `true`, simulates Kaggle cloud runs locally in seconds. |

Example: Change the retraining interval to 10 inputs:
```powershell
$env:CODEGEN_RETRAIN_THRESHOLD = "10"
```

---

## Self-Healing Diagnostics

CodeGen-RL includes automated diagnostic routines to resolve common platform issues without developer intervention. To run diagnostics:

```powershell
.venv\Scripts\python.exe -c "from skills.self_healer.diagnostics import SelfHealer; print(SelfHealer().run_diagnostics())"
```

Common repairs performed automatically:
- **UTF-8 BOM in Kaggle Token**: Automatically strips the `\xef\xbb\xbf` header created by PowerShell `Out-File` and re-applies read-only attributes.
- **Missing Base Model**: Detects missing Ollama models and initiates `ollama pull`.
- **Hanging Subprocesses**: Cleans orphaned temporary execution files and isolates failing code threads.

---

## Repository Structure

```text
ai-code-reviewer-rl/
├── README.md                              # Project documentation & quickstart
├── architecture.md                        # Technical design & mathematical formulation
├── agent.md                               # Operational protocol & self-healing specification
├── demo_e2e.py                            # Automated end-to-end demo runner
├── pyproject.toml                         # Project metadata and dependencies
├── config/
│   ├── __init__.py
│   └── settings.py                        # Pydantic settings & threshold config
├── storage/
│   ├── __init__.py
│   └── buffer.py                          # SQLite & JSONL interaction buffer
├── skills/
│   ├── ollama_manager/                    # Ollama streaming & Modelfile compiler
│   ├── sandbox_verifier/                  # Subprocess sandbox & AST parser
│   ├── reward_engine/                     # Multi-metric reward scorer
│   ├── kaggle_pipeline/                   # Headless Kaggle GPU API manager
│   └── self_healer/                       # Self-healing diagnostic engine
├── app/
│   ├── __init__.py
│   ├── generator.py                       # Prompt engineering & SLM completion
│   └── cli.py                             # Interactive Rich terminal CLI
├── harness/
│   ├── __init__.py
│   ├── mock_kaggle.py                     # Offline cloud simulation harness
│   ├── trainer_template.py                # Cloud training script executed on Kaggle GPU
│   └── orchestrator.py                    # Autonomous trigger & model hot-swap engine
└── tests/
    ├── test_sandbox.py                    # Sandbox & timeout tests
    ├── test_reward_engine.py              # Reward scoring tests
    ├── test_buffer_trigger.py             # Buffer persistence, threshold & gating tests
    ├── test_kaggle_pipeline.py            # Kaggle API & metadata tests
    └── test_e2e.py                        # Full end-to-end loop integration test
```

---

## License
MIT License. Built for local machine learning experimentation.
