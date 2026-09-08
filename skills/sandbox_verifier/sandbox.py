"""Safe subprocess code execution, AST parsing, and validation sandbox."""
from __future__ import annotations
import ast
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from config.settings import get_settings

@dataclass
class ExecutionResult:
    cleaned_code: str
    is_valid_syntax: bool
    syntax_error: Optional[str]
    is_success: bool
    stdout: str
    stderr: str
    exit_code: int
    duration_seconds: float
    timed_out: bool
    tests_passed: int
    tests_total: int

class CodeSandbox:
    def __init__(self, timeout_seconds: Optional[float] = None):
        settings = get_settings()
        self.timeout = timeout_seconds or settings.sandbox_timeout_seconds

    @staticmethod
    def clean_code(raw_output: str) -> str:
        """Extracts Python code from Markdown blocks or raw text robustly."""
        text = raw_output.strip()

        # 1. Closed code block: ```python ... ``` or ``` ... ```
        pattern = re.compile(r"```(?:python)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
        match = pattern.search(text)
        if match:
            return match.group(1).strip()

        # 2. Unclosed opening code block: text containing ```python or ```
        unclosed_pattern = re.compile(r"```(?:python)?\s*\n(.*)", re.DOTALL | re.IGNORECASE)
        match_unclosed = unclosed_pattern.search(text)
        if match_unclosed:
            cleaned = match_unclosed.group(1)
            cleaned = re.sub(r"```+\s*$", "", cleaned)
            return cleaned.strip()

        # 3. Strip any stray backtick lines
        lines = text.splitlines()
        filtered_lines = [line for line in lines if not line.strip().startswith("```")]
        return "\n".join(filtered_lines).strip()

    def validate_syntax(self, code: str) -> tuple[bool, Optional[str]]:
        """Verifies syntax using Python's AST parser."""
        try:
            ast.parse(code)
            return True, None
        except SyntaxError as e:
            return False, f"SyntaxError at line {e.lineno}, col {e.offset}: {e.msg}"

    def count_assertions(self, code: str) -> int:
        """Counts assert statements in the code."""
        try:
            tree = ast.parse(code)
            count = 0
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    count += 1
            return count
        except SyntaxError:
            return 0

    def execute(self, raw_code: str) -> ExecutionResult:
        cleaned = self.clean_code(raw_code)
        syntax_ok, syntax_err = self.validate_syntax(cleaned)

        if not syntax_ok:
            return ExecutionResult(
                cleaned_code=cleaned,
                is_valid_syntax=False,
                syntax_error=syntax_err,
                is_success=False,
                stdout="",
                stderr=syntax_err or "Syntax Error",
                exit_code=-1,
                duration_seconds=0.0,
                timed_out=False,
                tests_passed=0,
                tests_total=0,
            )

        total_asserts = self.count_assertions(cleaned)

        # Write to temporary file and execute in subprocess
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tmp:
            tmp.write(cleaned)
            tmp_path = Path(tmp.name)

        start_time = time.time()
        timed_out = False
        try:
            # Use sys.executable to ensure virtual environment Python is used
            proc = subprocess.run(
                [sys.executable, str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            duration = time.time() - start_time
            is_success = (proc.returncode == 0)
            stdout = proc.stdout
            stderr = proc.stderr
            exit_code = proc.returncode
            tests_passed = total_asserts if is_success else 0

        except subprocess.TimeoutExpired:
            duration = time.time() - start_time
            timed_out = True
            is_success = False
            stdout = ""
            stderr = f"Execution timed out after {self.timeout} seconds."
            exit_code = -9
            tests_passed = 0
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        return ExecutionResult(
            cleaned_code=cleaned,
            is_valid_syntax=True,
            syntax_error=None,
            is_success=is_success,
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            duration_seconds=duration,
            timed_out=timed_out,
            tests_passed=tests_passed,
            tests_total=total_asserts,
        )
