"""Unit tests for multi-objective reward calculation."""
from skills.reward_engine.scorer import RewardEngine
from skills.sandbox_verifier.sandbox import ExecutionResult

def test_reward_for_perfect_code():
    engine = RewardEngine()
    result = ExecutionResult(
        cleaned_code='def f(x):\n    """Docstring."""\n    return x\nassert f(1) == 1',
        is_valid_syntax=True,
        syntax_error=None,
        is_success=True,
        stdout="",
        stderr="",
        exit_code=0,
        duration_seconds=0.05,
        timed_out=False,
        tests_passed=1,
        tests_total=1,
    )
    breakdown = engine.compute(result)
    assert breakdown.syntax_reward > 0
    assert breakdown.execution_reward > 0
    assert breakdown.test_reward > 0
    assert breakdown.total_reward > 3.0

def test_reward_for_syntax_error():
    engine = RewardEngine()
    result = ExecutionResult(
        cleaned_code='def bad(',
        is_valid_syntax=False,
        syntax_error="SyntaxError",
        is_success=False,
        stdout="",
        stderr="SyntaxError",
        exit_code=-1,
        duration_seconds=0.0,
        timed_out=False,
        tests_passed=0,
        tests_total=0,
    )
    breakdown = engine.compute(result)
    assert breakdown.syntax_reward == -2.0
    assert breakdown.total_reward < 0

def test_reward_for_timeout():
    engine = RewardEngine()
    result = ExecutionResult(
        cleaned_code='while True: pass',
        is_valid_syntax=True,
        syntax_error=None,
        is_success=False,
        stdout="",
        stderr="timed out",
        exit_code=-9,
        duration_seconds=5.0,
        timed_out=True,
        tests_passed=0,
        tests_total=0,
    )
    breakdown = engine.compute(result)
    assert breakdown.execution_reward < -4.0
