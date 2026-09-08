"""Multi-objective reward scoring for generated Python code."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from skills.sandbox_verifier.sandbox import ExecutionResult

@dataclass
class RewardBreakdown:
    total_reward: float
    syntax_reward: float
    execution_reward: float
    test_reward: float
    style_reward: float
    user_reward: float

class RewardEngine:
    def __init__(
        self,
        weight_syntax: float = 1.0,
        weight_exec: float = 2.0,
        weight_test: float = 1.5,
        weight_style: float = 0.5,
        weight_user: float = 1.0,
    ):
        self.w_syntax = weight_syntax
        self.w_exec = weight_exec
        self.w_test = weight_test
        self.w_style = weight_style
        self.w_user = weight_user

    def compute(
        self,
        result: ExecutionResult,
        user_rating: Optional[float] = None,
    ) -> RewardBreakdown:
        # 1. Syntax Reward
        if result.is_valid_syntax:
            r_syntax = 1.0
        else:
            r_syntax = -2.0

        # 2. Execution Reward
        if not result.is_valid_syntax:
            r_exec = 0.0
        elif result.timed_out:
            r_exec = -2.5
        elif result.is_success:
            r_exec = 1.0
        else:
            r_exec = -1.5

        # 3. Test Reward (assertions)
        if result.tests_total > 0:
            ratio = result.tests_passed / result.tests_total
            r_test = ratio * 1.5
        elif result.is_success:
            r_test = 0.5  # Ran successfully even without explicit assert
        else:
            r_test = 0.0

        # 4. Style / Quality Heuristics
        r_style = 0.0
        code = result.cleaned_code
        if '"""' in code or "'''" in code:
            r_style += 0.3  # Docstring present
        if "def " in code or "class " in code:
            r_style += 0.2  # Modular construct

        # 5. User Rating (-1.0 to +1.0)
        r_user = float(user_rating) if user_rating is not None else 0.0

        # Composite Weighted Total
        total = (
            (r_syntax * self.w_syntax)
            + (r_exec * self.w_exec)
            + (r_test * self.w_test)
            + (r_style * self.w_style)
            + (r_user * self.w_user)
        )

        return RewardBreakdown(
            total_reward=round(total, 3),
            syntax_reward=round(r_syntax * self.w_syntax, 3),
            execution_reward=round(r_exec * self.w_exec, 3),
            test_reward=round(r_test * self.w_test, 3),
            style_reward=round(r_style * self.w_style, 3),
            user_reward=round(r_user * self.w_user, 3),
        )
