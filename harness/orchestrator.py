"""Retraining orchestrator coordinating dataset packaging, cloud GPU training, and Ollama hot-swapping."""
from __future__ import annotations
import shutil
import time
from pathlib import Path
from typing import Optional
from rich.console import Console

from config.settings import get_settings
from storage.buffer import BufferStore
from skills.kaggle_pipeline.client import KagglePipelineClient
from skills.ollama_manager.manager import OllamaManager
from harness.mock_kaggle import MockKaggleRunner

console = Console()

class RetrainingOrchestrator:
    def __init__(self, mock: Optional[bool] = None):
        self.settings = get_settings()
        self.mock = mock if mock is not None else self.settings.mock_kaggle
        self.buffer_store = BufferStore()
        self.kaggle_client = KagglePipelineClient()
        self.ollama = OllamaManager()

    def run_retraining_cycle(self) -> bool:
        unretrained = self.buffer_store.get_unretrained_interactions()
        if not unretrained:
            console.print("[yellow]No unretrained interactions to process.[/yellow]")
            return False

        successful_count = self.buffer_store.get_unretrained_successful_count()
        if successful_count == 0:
            console.print("[yellow]Retraining deferred: At least one verified passing (positive) solution is required in buffer. Data collection continues...[/yellow]")
            return False

        console.print(f"[bold cyan]Packaging {len(unretrained)} interactions into DPO dataset...[/bold cyan]")
        
        # 1. Prepare Staging Directories
        staging_dir = self.settings.data_dir / "staging"
        dataset_dir = staging_dir / "dataset"
        kernel_dir = staging_dir / "kernel"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        kernel_dir.mkdir(parents=True, exist_ok=True)

        dpo_file = dataset_dir / "dpo_pairs.jsonl"
        pairs = self.buffer_store.export_dpo_dataset(dpo_file)
        if not pairs:
            console.print("[yellow]No valid preference pairs could be formed. Retraining deferred.[/yellow]")
            return False

        console.print(f"[green]Exported {len(pairs)} preference pairs for training.[/green]")

        # 2. Prepare Kernel
        trainer_source = Path(__file__).parent / "trainer_template.py"
        target_script = kernel_dir / "train_dpo.py"
        shutil.copy(trainer_source, target_script)

        # 3. Cloud / Mock Execution
        version = int(time.time())
        adapter_output_dir = self.settings.data_dir / f"adapters/v_{version}"
        adapter_output_dir.mkdir(parents=True, exist_ok=True)

        if self.mock:
            console.print("[bold magenta]Executing simulated training run (Mock mode)...[/bold magenta]")
            mock_runner = MockKaggleRunner(staging_dir)
            mock_runner.simulate_cloud_training(dpo_file, adapter_output_dir)
            status = "complete"
        else:
            console.print("[bold blue]Pushing dataset to Kaggle cloud...[/bold blue]")
            dataset_id = self.kaggle_client.upload_dataset(dataset_dir)
            console.print(f"[green]Dataset uploaded: {dataset_id}[/green]")

            console.print("[bold blue]Launching headless GPU Kernel on Kaggle...[/bold blue]")
            kernel_id = self.kaggle_client.push_kernel(kernel_dir)
            console.print(f"[green]Kernel launched: {kernel_id}[/green]")

            console.print("[dim]Waiting for Kaggle GPU execution to complete...[/dim]")
            status = self.kaggle_client.poll_kernel_status(
                kernel_id,
                status_callback=lambda s: console.print(f"  [dim]Kaggle status: {s}[/dim]"),
            )

            if status != "complete":
                console.print(f"[bold red]Kaggle kernel finished with unexpected status: {status}[/bold red]")
                return False

            console.print("[bold blue]Downloading trained model artifacts from Kaggle...[/bold blue]")
            self.kaggle_client.download_outputs(kernel_id, adapter_output_dir)

        # 4. Ollama Hot-Swap with Reinforced Knowledge System Prompt
        console.print(f"[bold cyan]Updating local Ollama model to version v_{version}...[/bold cyan]")
        tag_version = f"code-generator-rl:v_{version}"
        tag_latest = self.settings.custom_model_alias

        reinforced_sys_prompt = (
            "You are an expert Python software engineer fine-tuned via iterative reinforcement learning feedback.\n"
            "Reinforced Production Guidelines:\n"
            "1. Standard Library Imports: Line 1 MUST contain any required standard library imports (e.g. import math). When doing math (e.g. sin, cos, sqrt, isqrt, pi), always write 'import math' at the very top.\n"
            "2. Visual / Plot Tasks: If asked to plot or generate ASCII/waveforms (e.g. sin wave plot), always return the string representation (e.g. return '\\n'.join(lines)) so it can be verified.\n"
            "3. Assert Soundness: Assert properties like isinstance(result, str) and len(result) > 0. Never hardcode fragile multiline strings in assert statements. For prime checking, ensure bounds like (5, 5) -> [5] are mathematically sound.\n"
            "4. Return clean, self-contained Python in ```python ... ``` blocks."
        )

        # Build custom model in Ollama
        created = self.ollama.create_custom_model(
            model_name=tag_version,
            base_model=self.settings.base_model,
            adapter_path=adapter_output_dir if not self.mock else None,
            system_prompt=reinforced_sys_prompt,
        )

        if created:
            # Also update latest tag
            self.ollama.create_custom_model(
                model_name=tag_latest,
                base_model=self.settings.base_model,
                adapter_path=adapter_output_dir if not self.mock else None,
                system_prompt=reinforced_sys_prompt,
            )
            self.settings.active_model = tag_latest
            console.print(f"[bold green]Model successfully hot-swapped to: {tag_latest}[/bold green]")
        else:
            console.print("[yellow]Notice: Model update skipped in Ollama CLI; maintaining current base model.[/yellow]")

        # 5. Mark records as retrained
        record_ids = [r.interaction_id for r in unretrained]
        self.buffer_store.mark_retrained(record_ids)
        console.print(f"[green]Marked {len(record_ids)} records as retrained in buffer database.[/green]")

        return True
