"""Unit tests for the isolated execution sandbox and AST validation."""
import pytest
from skills.sandbox_verifier.sandbox import CodeSandbox

def test_markdown_code_stripping():
    sandbox = CodeSandbox()
    raw = "Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```\nEnjoy!"
    cleaned = sandbox.clean_code(raw)
    assert cleaned == "def add(a, b):\n    return a + b"

    # Unclosed code fence
    raw_unclosed = "```python\ndef sub(a, b):\n    return a - b"
    assert sandbox.clean_code(raw_unclosed) == "def sub(a, b):\n    return a - b"

    # Stray backticks
    raw_stray = "```\ndef mul(a, b):\n    return a * b\n```"
    assert sandbox.clean_code(raw_stray) == "def mul(a, b):\n    return a * b"

def test_syntax_validation_valid():
    sandbox = CodeSandbox()
    valid_code = "def square(x):\n    return x * x\nassert square(4) == 16"
    ok, err = sandbox.validate_syntax(valid_code)
    assert ok is True
    assert err is None

def test_syntax_validation_invalid():
    sandbox = CodeSandbox()
    invalid_code = "def broken(x\n    return x"
    ok, err = sandbox.validate_syntax(invalid_code)
    assert ok is False
    assert "SyntaxError" in err

def test_successful_execution():
    sandbox = CodeSandbox()
    code = """
def multiply(a, b):
    return a * b

assert multiply(3, 4) == 12
assert multiply(0, 5) == 0
"""
    result = sandbox.execute(code)
    assert result.is_valid_syntax is True
    assert result.is_success is True
    assert result.exit_code == 0
    assert result.tests_passed == 2
    assert result.tests_total == 2
    assert result.timed_out is False

def test_runtime_failure():
    sandbox = CodeSandbox()
    code = """
def faulty():
    return 10 / 0

faulty()
"""
    result = sandbox.execute(code)
    assert result.is_valid_syntax is True
    assert result.is_success is False
    assert result.exit_code != 0
    assert "ZeroDivisionError" in result.stderr

def test_infinite_loop_timeout():
    sandbox = CodeSandbox(timeout_seconds=1.0)
    code = """
while True:
    pass
"""
    result = sandbox.execute(code)
    assert result.is_valid_syntax is True
    assert result.is_success is False
    assert result.timed_out is True
    assert "timed out" in result.stderr.lower()
