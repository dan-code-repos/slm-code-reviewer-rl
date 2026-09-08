"""Unit tests for the interaction buffer store and retraining trigger threshold."""
import tempfile
from pathlib import Path
from storage.buffer import BufferStore

def test_buffer_recording_and_threshold():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        jsonl_path = Path(tmpdir) / "test.jsonl"
        store = BufferStore(db_path=db_path, jsonl_path=jsonl_path)

        assert store.get_unretrained_count() == 0

        # Record 4 interactions
        for i in range(4):
            store.record_interaction(
                prompt=f"Prompt {i}",
                generated_code=f"print({i})",
                syntax_valid=True,
                execution_success=True,
                stdout=f"{i}\n",
                stderr="",
                tests_passed=1,
                tests_total=1,
                reward_score=3.5,
            )

        assert store.get_unretrained_count() == 4

        # Record 5th interaction
        store.record_interaction(
            prompt="Prompt 4",
            generated_code="print(4)",
            syntax_valid=True,
            execution_success=True,
            stdout="4\n",
            stderr="",
            tests_passed=1,
            tests_total=1,
            reward_score=3.5,
        )

        assert store.get_unretrained_count() == 5

        # Export DPO pairs
        dpo_file = Path(tmpdir) / "dpo.jsonl"
        pairs = store.export_dpo_dataset(dpo_file)
        assert len(pairs) == 5
        assert dpo_file.exists()

        # Mark retrained
        records = store.get_unretrained_interactions()
        store.mark_retrained([r.interaction_id for r in records])
        assert store.get_unretrained_count() == 0

def test_buffer_checkpoint_lookup():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        jsonl_path = Path(tmpdir) / "test.jsonl"
        store = BufferStore(db_path=db_path, jsonl_path=jsonl_path)

        # Empty lookup
        assert store.get_latest_interaction_by_prompt("Non-existent prompt") is None

        # Record interaction
        store.record_interaction(
            prompt="Fibonacci function",
            generated_code="def fib(n): return n",
            syntax_valid=True,
            execution_success=True,
            stdout="",
            stderr="",
            tests_passed=2,
            tests_total=2,
            reward_score=4.0,
        )

        cached = store.get_latest_interaction_by_prompt("Fibonacci function")
        assert cached is not None
        assert cached.prompt == "Fibonacci function"
        assert cached.generated_code == "def fib(n): return n"
        assert cached.reward_score == 4.0

def test_buffer_failed_only_no_positive_pairs():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        jsonl_path = Path(tmpdir) / "test.jsonl"
        store = BufferStore(db_path=db_path, jsonl_path=jsonl_path)

        # Record 5 failed interactions (all reward_score < 1.0)
        for i in range(5):
            store.record_interaction(
                prompt="Prime numbers",
                generated_code=f"# bad code {i}",
                syntax_valid=True,
                execution_success=False,
                stdout="",
                stderr="AssertionError: Test case 2 failed",
                tests_passed=0,
                tests_total=3,
                reward_score=-1.5,
            )

        assert store.get_unretrained_count() == 5
        assert store.get_unretrained_successful_count() == 0

        # Export DPO pairs should produce 0 pairs because no positive exemplar exists
        dpo_file = Path(tmpdir) / "dpo.jsonl"
        pairs = store.export_dpo_dataset(dpo_file)
        assert len(pairs) == 0
