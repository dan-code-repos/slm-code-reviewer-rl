"""Unit tests for the Kaggle pipeline client and metadata generation."""
import json
import tempfile
from pathlib import Path
from skills.kaggle_pipeline.client import KagglePipelineClient

def test_mock_kaggle_pipeline():
    client = KagglePipelineClient()
    client.mock = True

    with tempfile.TemporaryDirectory() as tmpdir:
        folder = Path(tmpdir)
        (folder / "dpo_pairs.jsonl").write_text('{"prompt": "hi", "chosen": "a", "rejected": "b"}\n', encoding="utf-8")

        dataset_id = client.upload_dataset(folder)
        assert "mock_user" in dataset_id

        kernel_id = client.push_kernel(folder)
        assert "codegen-rl-trainer" in kernel_id

        status = client.poll_kernel_status(kernel_id)
        assert status == "complete"

        out_dir = folder / "outputs"
        client.download_outputs(kernel_id, out_dir)
        assert (out_dir / "adapter_config.json").exists()

def test_normalize_kernel_id():
    client = KagglePipelineClient()
    client.mock = True

    assert client.normalize_kernel_id("/code/danseeks/codegen-rl-trainer") == "danseeks/codegen-rl-trainer"
    assert client.normalize_kernel_id("https://www.kaggle.com/code/danseeks/codegen-rl-trainer") == "danseeks/codegen-rl-trainer"
    assert client.normalize_kernel_id("danseeks/codegen-rl-trainer") == "danseeks/codegen-rl-trainer"
    assert client.normalize_kernel_id("codegen-rl-trainer") == "mock_user/codegen-rl-trainer"
