"""End-to-end integration test verifying generation, sandboxing, threshold trigger, and orchestrator."""
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

from config.settings import Settings
from storage.buffer import BufferStore
from skills.sandbox_verifier.sandbox import CodeSandbox
from skills.reward_engine.scorer import RewardEngine
from harness.orchestrator import RetrainingOrchestrator
from app.generator import CodeGenerator

def test_full_autonomous_loop():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        settings = Settings(
            retrain_threshold=3,  # Set threshold to 3 for fast test
            mock_kaggle=True,
            data_dir=tmp_path / "data",
            buffer_file=tmp_path / "data/buffer.jsonl",
            db_file=tmp_path / "data/buffer.db",
        )

        mock_ollama = MagicMock()
        # Mock code responses with valid Python and assert statements
        mock_ollama.generate.return_value = """```python
def add(a, b):
    return a + b

assert add(1, 2) == 3
```"""
        mock_ollama.create_custom_model.return_value = True

        generator = CodeGenerator(mock_ollama)
        sandbox = CodeSandbox()
        reward_engine = RewardEngine()
        buffer_store = BufferStore(db_path=settings.db_file, jsonl_path=settings.buffer_file)
        
        orchestrator = RetrainingOrchestrator(mock=True)
        orchestrator.settings = settings
        orchestrator.buffer_store = buffer_store
        orchestrator.ollama = mock_ollama

        # Simulate 3 user inputs to hit threshold
        for i in range(3):
            prompt = f"Implement addition function test {i}"
            raw = generator.generate_code(prompt)
            result = sandbox.execute(raw)
            rewards = reward_engine.compute(result)

            assert result.is_valid_syntax is True
            assert result.is_success is True
            assert rewards.total_reward > 0

            buffer_store.record_interaction(
                prompt=prompt,
                generated_code=result.cleaned_code,
                syntax_valid=result.is_valid_syntax,
                execution_success=result.is_success,
                stdout=result.stdout,
                stderr=result.stderr,
                tests_passed=result.tests_passed,
                tests_total=result.tests_total,
                reward_score=rewards.total_reward,
            )

        assert buffer_store.get_unretrained_count() == 3

        # Trigger retraining cycle
        success = orchestrator.run_retraining_cycle()
        assert success is True
        assert buffer_store.get_unretrained_count() == 0
