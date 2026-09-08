"""Prompt construction and Ollama code generation logic."""
from __future__ import annotations
from typing import Generator, Optional
from config.settings import get_settings
from skills.ollama_manager.manager import OllamaManager

SYSTEM_PROMPT = """You are an expert Python software engineer.
Write a concise, clean, self-contained Python function with 2 assert test statements.
Mandatory Guidelines:
1. Standard Library Imports: Line 1 MUST contain all required standard library imports (e.g. import math). When doing mathematical computations (sin, cos, sqrt, isqrt, pi, log, primes), ALWAYS write 'import math' at the very top. Never omit import statements.
2. Visual / Plotting / Printing Tasks: If the task is to generate a plot, waveform, or ASCII art (e.g. sin wave plot), the function MUST build and return the string representation (e.g. return "\\n".join(lines)) so it can be verified.
3. Assert Test Soundness:
   - For visual/plotting tasks, assert that the returned value is a non-empty string: assert isinstance(result, str) and len(result) > 0 (or result is not None). Never hardcode fragile multi-line string matches in assert statements.
   - For algorithmic tasks (like prime numbers), ensure test boundary expectations are mathematically accurate (e.g. find_primes(5, 5) -> [5]).
   - Never call len() on a function that returns None.
4. Keep the entire solution concise and self-contained (under 25 lines).
Wrap your Python code in a ```python ... ``` block."""

REPAIR_SYSTEM_PROMPT = """You are an expert Python debugger and code repair agent.
Fix the provided Python code so that it executes cleanly in sandbox, imports all required libraries, and passes all assert statements.
Mandatory Repair Rules:
1. Standard Library Imports: Line 1 MUST be standard library imports (e.g. import math). If the error was NameError: name 'math' is not defined, add 'import math' at line 1.
2. Visual / Plotting Tasks:
   - If the task is plotting or visual wave rendering (e.g. sin wave plot), make sure the function returns the string (e.g. return "\\n".join(lines)).
   - Simplify assert statements to check property types: assert isinstance(result, str) and len(result) > 0, rather than exact multi-line string matching.
3. Assertion Errors: If an AssertionError occurred, check whether the function or the test assertion was flawed. Ensure test expectations are mathematically accurate.
4. Return only the corrected Python code wrapped in a ```python ... ``` block."""

class CodeGenerator:
    def __init__(self, ollama: Optional[OllamaManager] = None):
        self.settings = get_settings()
        self.ollama = ollama or OllamaManager(self.settings.ollama_base_url)

    def generate_code(self, task_prompt: str, model: Optional[str] = None) -> str:
        """Generates complete Python code for a user task."""
        user_message = f"Task: {task_prompt}\n\nPlease implement the concise Python solution with 2 assert tests."
        return self.ollama.generate(
            prompt=user_message,
            model=model or self.settings.active_model,
            system=SYSTEM_PROMPT,
            temperature=0.2,
        )

    def generate_code_stream(
        self,
        task_prompt: str,
        model: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """Streams generated code tokens chunk-by-chunk."""
        user_message = f"Task: {task_prompt}\n\nPlease implement the concise Python solution with 2 assert tests."
        yield from self.ollama.generate_stream(
            prompt=user_message,
            model=model or self.settings.active_model,
            system=SYSTEM_PROMPT,
            temperature=0.2,
        )

    def repair_code_stream(
        self,
        task_prompt: str,
        failed_code: str,
        error_traceback: str,
        cumulative_errors: Optional[list[str]] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
    ) -> Generator[str, None, None]:
        """Streams a corrected Python code version incorporating all cumulative errors encountered."""
        if cumulative_errors and len(cumulative_errors) > 1:
            error_sections = []
            for idx, err in enumerate(cumulative_errors, start=1):
                clean_err = err.strip()
                error_sections.append(f"--- Attempt {idx} Error ---\n{clean_err}")
            history_text = "\n\n".join(error_sections)
            error_block = (
                f"Cumulative History of Errors Encountered Across Attempts:\n"
                f"{history_text}\n\n"
                f"Most Recent Error Traceback:\n{error_traceback.strip()}"
            )
        else:
            error_block = f"Execution Error / Traceback:\n{error_traceback.strip()}"

        repair_message = (
            f"Task: {task_prompt}\n\n"
            f"The latest implementation failed execution in sandbox:\n"
            f"```python\n{failed_code}\n```\n\n"
            f"{error_block}\n\n"
            f"Instructions:\n"
            f"1. Fix all errors above simultaneously.\n"
            f"2. Ensure all standard library imports (e.g. import math) are included at the top.\n"
            f"3. Ensure the function returns the value being tested by assert statements.\n"
            f"4. If an assertion failed, verify whether the function or the test expectation was flawed, and ensure the test case is mathematically correct.\n"
            f"5. Keep the function concise and ensure all assert statements are complete and brackets are closed."
        )
        yield from self.ollama.generate_stream(
            prompt=repair_message,
            model=model or self.settings.active_model,
            system=REPAIR_SYSTEM_PROMPT,
            temperature=temperature,
        )
