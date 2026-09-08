"""Automated end-to-end demonstration runner for CodeGen-RL."""
import time
from rich.console import Console
from rich.panel import Panel

from config.settings import get_settings
from storage.buffer import BufferStore
from skills.ollama_manager.manager import OllamaManager
from skills.sandbox_verifier.sandbox import CodeSandbox
from skills.reward_engine.scorer import RewardEngine
from app.generator import CodeGenerator
from harness.orchestrator import RetrainingOrchestrator
from app.cli import process_interaction

console = Console()

DEMO_PROMPTS = [
    "Write a short function to check if a string is a palindrome with 2 assert tests",
    "Write a short function to calculate nth Fibonacci number with 2 assert tests",
    "Write a short function to find the maximum element in a list without max() with 2 assert tests",
    "Write a short function to count frequency of characters in a string with 2 assert tests",
    "Write a short function to reverse words in a sentence with 2 assert tests",
]

def run_demo(mock: bool = True, retrain_only: bool = False, use_checkpoint: bool = True):
    settings = get_settings()
    settings.mock_kaggle = mock

    console.print(Panel(
        f"[bold cyan]CodeGen-RL: Automated End-to-End Demonstration[/bold cyan]\n"
        f"Base Model: [yellow]{settings.base_model}[/yellow]\n"
        f"Retrain Trigger: [magenta]Every {settings.retrain_threshold} inputs[/magenta]\n"
        f"Mode: {'[green]Mock Kaggle (Instant Local Simulation)[/green]' if mock else '[blue]Live Headless Kaggle Cloud GPU[/blue]'}"
        + ("\nCheckpoint: [dim cyan]Enabled (skips regeneration of previously processed prompts)[/dim cyan]" if use_checkpoint else "")
        + ("\nAction: [bold yellow]--retrain-only (Bypassing prompt loop directly to retraining cycle)[/bold yellow]" if retrain_only else ""),
        border_style="cyan"
    ))

    buffer_store = BufferStore()
    orchestrator = RetrainingOrchestrator(mock=mock)

    if retrain_only:
        console.print(f"\n[bold yellow]>>> Direct Retraining Trigger <<<[/bold yellow]")
        unretrained = buffer_store.get_unretrained_count()
        console.print(f"Found [magenta]{unretrained}[/magenta] unretrained interactions in buffer checkpoint.")
        success = orchestrator.run_retraining_cycle()
        if success:
            console.print("\n[bold green]=== Retraining Cycle Completed Successfully! ===[/bold green]")
        else:
            console.print("\n[bold red]=== Retraining Cycle Failed. See logs above. ===[/bold red]")
        return

    ollama = OllamaManager()
    if not ollama.is_healthy():
        console.print(f"[bold red]Error: Ollama is not running at {settings.ollama_base_url}.[/bold red]")
        return

    with console.status(f"[bold cyan]Checking local model readiness ({settings.base_model})...[/bold cyan]"):
        ollama.ensure_model(settings.base_model)

    sandbox = CodeSandbox(settings.sandbox_timeout_seconds)
    reward_engine = RewardEngine()
    generator = CodeGenerator(ollama)

    for idx, prompt in enumerate(DEMO_PROMPTS, start=1):
        console.print(f"\n[bold green]>>> Demo Step {idx}/{len(DEMO_PROMPTS)} <<<[/bold green]")
        process_interaction(
            prompt=prompt,
            generator=generator,
            sandbox=sandbox,
            reward_engine=reward_engine,
            buffer_store=buffer_store,
            orchestrator=orchestrator,
            settings=settings,
            use_checkpoint=use_checkpoint,
        )
        time.sleep(1)

    console.print("\n[bold green]=== End-to-End Demonstration Completed Successfully! ===[/bold green]")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CodeGen-RL End-to-End Demonstration")
    parser.add_argument("--live", action="store_true", help="Use live Kaggle cloud GPU instead of mock")
    parser.add_argument("--retrain-only", action="store_true", help="Directly trigger retraining on existing buffer data without generating prompts")
    parser.add_argument("--no-checkpoint", action="store_true", help="Disable buffer checkpoints and force full re-generation of all prompts")
    args = parser.parse_args()
    run_demo(
        mock=not args.live,
        retrain_only=args.retrain_only,
        use_checkpoint=not args.no_checkpoint,
    )
