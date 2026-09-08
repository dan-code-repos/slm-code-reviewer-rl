"""Mock Kaggle cloud runner for offline testing and rapid local verification."""
from __future__ import annotations
import json
import shutil
import time
from pathlib import Path

class MockKaggleRunner:
    def __init__(self, staging_dir: Path):
        self.staging_dir = staging_dir

    def simulate_cloud_training(self, dataset_path: Path, output_dir: Path):
        """Simulates a cloud GPU training run locally in under 2 seconds."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Read dataset
        count = 0
        if dataset_path.exists():
            with open(dataset_path, "r", encoding="utf-8") as f:
                count = sum(1 for line in f if line.strip())

        # Generate mock adapter files
        adapter_config = {
            "base_model": "qwen2.5-coder:1.5b",
            "samples_trained": count,
            "simulated": True,
            "epoch": 1,
            "loss": 0.281,
        }
        (output_dir / "adapter_config.json").write_text(json.dumps(adapter_config, indent=2), encoding="utf-8")
        (output_dir / "training_metrics.json").write_text(
            json.dumps({"loss": 0.281, "samples": count, "cloud": "Kaggle-GPU-Mock"}, indent=2),
            encoding="utf-8"
        )
        (output_dir / "adapter_model.bin").write_bytes(b"MOCK_LORA_WEIGHTS")
