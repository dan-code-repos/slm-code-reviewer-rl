"""Interactive Rich-powered CLI for CodeGen-RL Code Generator."""
from __future__ import annotations
import argparse
import sys
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from config.settings import get_settings
from storage.buffer import BufferStore
from skills.ollama_manager.manager import OllamaManager
from skills.sandbox_verifier.sandbox import CodeSandbox
from skills.reward_engine.scorer import RewardEngine
from app.generator import CodeGenerator
from harness.orchestrator import RetrainingOrchestrator

console = Console()

def display_banner(settings, buffer_store: BufferStore):
    unretrained = buffer_store.get_unretrained_count()
    successful = buffer_store.get_unretrained_successful_count()
    threshold = settings.retrain_threshold
    
    table = Table(title="[bold cyan]CodeGen-RL: Autonomous Python Code Generator[/bold cyan]", show_header=False)
    table.add_row("[bold green]Active Model:[/bold green]", f"[yellow]{settings.active_model}[/yellow]")
    table.add_row("[bold green]Ollama URL:[/bold green]", settings.ollama_base_url)
    table.add_row("[bold green]Retraining Threshold:[/bold green]", f"Every {threshold} inputs")
    table.add_row("[bold green]Progress to Retrain:[/bold green]", f"[bold magenta]{unretrained}/{threshold}[/bold magenta] logged ([bold green]{successful} positive[/bold green])")
    console.print(table)
    console.print()

def process_interaction(
    prompt: str,
    generator: CodeGenerator,
    sandbox: CodeSandbox,
    reward_engine: RewardEngine,
    buffer_store: BufferStore,
    orchestrator: RetrainingOrchestrator,
    settings,
    use_checkpoint: bool = False,
):
    console.print(f"\n[bold blue]Prompt:[/bold blue] {prompt}")
    
    # 0. Checkpoint Cache Lookup
    cached = buffer_store.get_latest_interaction_by_prompt(prompt) if use_checkpoint else None
    if cached:
        console.print("[dim cyan]Checkpoint: Using pre-generated code from buffer (skipping SLM generation)...[/dim cyan]")
        cleaned_code = cached.generated_code
        syntax = Syntax(cleaned_code, "python", theme="monokai", line_numbers=True)
        console.print(Panel(syntax, title="Generated Code (From Buffer Checkpoint)", border_style="cyan"))

        status_table = Table(title="Sandbox Verification & Reward Diagnostics (Cached)")
        status_table.add_column("Check", style="cyan")
        status_table.add_column("Result", style="bold")
        status_table.add_column("Reward Component", style="magenta")

        syntax_status = "[green]VALID[/green]" if cached.syntax_valid else "[red]FAIL[/red]"
        status_table.add_row("AST Syntax", syntax_status, "+1.00" if cached.syntax_valid else "-2.00")
        exec_status = "[green]SUCCESS[/green]" if cached.execution_success else "[red]ERROR[/red]"
        status_table.add_row("Subprocess Execution", exec_status, "+2.00" if cached.execution_success else "-1.50")
        test_status = f"{cached.tests_passed}/{cached.tests_total} passed" if cached.tests_total > 0 else "None detected"
        status_table.add_row("Unit Assertions", test_status, f"{cached.reward_score - (1.0 if cached.syntax_valid else -2.0) - (2.0 if cached.execution_success else -1.5):+.2f}")
        status_table.add_row("[bold]Total Reward[/bold]", f"[bold green]{cached.reward_score:+.2f}[/bold green]", "")
        console.print(status_table)
    else:
        # 1. Generation
        chunks = []
        with console.status("[bold cyan]Generating code with local SLM...[/bold cyan]", spinner="dots") as status:
            for chunk in generator.generate_code_stream(prompt):
                chunks.append(chunk)
                status.update(f"[bold cyan]Generating code with local SLM ({len(chunks)} token chunks)...[/bold cyan]")
        raw_response = "".join(chunks)
        cleaned_code = sandbox.clean_code(raw_response)

        syntax = Syntax(cleaned_code, "python", theme="monokai", line_numbers=True)
        console.print(Panel(syntax, title="Generated Code", border_style="blue"))

        # 2. Sandboxed Execution & Verification
        console.print("[dim]Running in execution sandbox...[/dim]")
        exec_result = sandbox.execute(raw_response)

        # 3. Reward Calculation
        rewards = reward_engine.compute(exec_result)

        # 4. Display Results
        status_table = Table(title="Sandbox Verification & Reward Diagnostics")
        status_table.add_column("Check", style="cyan")
        status_table.add_column("Result", style="bold")
        status_table.add_column("Reward Component", style="magenta")

        # Syntax
        syntax_status = "[green]VALID[/green]" if exec_result.is_valid_syntax else f"[red]FAIL: {exec_result.syntax_error}[/red]"
        status_table.add_row("AST Syntax", syntax_status, f"{rewards.syntax_reward:+.2f}")

        # Execution
        if exec_result.timed_out:
            exec_status = "[red]TIMEOUT (>5s)[/red]"
        elif exec_result.is_success:
            exec_status = f"[green]SUCCESS (exit 0 in {exec_result.duration_seconds:.2f}s)[/green]"
        else:
            err_lines = [line.strip() for line in exec_result.stderr.splitlines() if line.strip()]
            summary_err = err_lines[-1] if err_lines else f"exit code {exec_result.exit_code}"
            exec_status = f"[red]ERROR: {summary_err}[/red]"
        status_table.add_row("Subprocess Execution", exec_status, f"{rewards.execution_reward:+.2f}")

        # Assertions / Tests
        test_status = f"{exec_result.tests_passed}/{exec_result.tests_total} passed" if exec_result.tests_total > 0 else "None detected"
        status_table.add_row("Unit Assertions", test_status, f"{rewards.test_reward:+.2f}")

        # Total
        status_table.add_row("[bold]Total Reward[/bold]", f"[bold green]{rewards.total_reward:+.2f}[/bold green]", "")
        console.print(status_table)

        # 5. Record Initial Interaction to Buffer
        record = buffer_store.record_interaction(
            prompt=prompt,
            generated_code=cleaned_code,
            syntax_valid=exec_result.is_valid_syntax,
            execution_success=exec_result.is_success,
            stdout=exec_result.stdout,
            stderr=exec_result.stderr,
            tests_passed=exec_result.tests_passed,
            tests_total=exec_result.tests_total,
            reward_score=rewards.total_reward,
        )
        console.print(f"[bold green]Initial interaction logged:[/bold green] ID [dim]{record.interaction_id[:8]}...[/dim] -> Saved to [yellow]{settings.buffer_file}[/yellow]")

        # 6. Autonomous Iterative Self-Healing on Failure (Up to max_repair_attempts)
        current_code = cleaned_code
        current_error = exec_result.stderr
        current_exec = exec_result
        current_reward = rewards.total_reward
        max_attempts = settings.max_repair_attempts

        if not exec_result.is_success and max_attempts > 0:
            cumulative_errors = [exec_result.stderr.strip()]
            for attempt in range(1, max_attempts + 1):
                attempt_temp = 0.1 if attempt == 1 else (0.25 if attempt == 2 else 0.40)
                console.print(f"\n[bold yellow]Self-Healing (Attempt {attempt}/{max_attempts}, temp {attempt_temp}): Passing error history to SLM for repair...[/bold yellow]")
                repair_chunks = []
                with console.status(f"[bold yellow]Generating repaired code (Attempt {attempt}/{max_attempts})...[/bold yellow]", spinner="dots") as status:
                    for chunk in generator.repair_code_stream(
                        task_prompt=prompt,
                        failed_code=current_code,
                        error_traceback=current_error,
                        cumulative_errors=cumulative_errors,
                        temperature=attempt_temp,
                    ):
                        repair_chunks.append(chunk)
                        status.update(f"[bold yellow]Generating repaired code ({len(repair_chunks)} token chunks)...[/bold yellow]")

                repaired_raw = "".join(repair_chunks)
                repaired_cleaned = sandbox.clean_code(repaired_raw)
                repaired_syntax = Syntax(repaired_cleaned, "python", theme="monokai", line_numbers=True)
                console.print(Panel(repaired_syntax, title=f"Self-Healed Code Candidate (Attempt {attempt}/{max_attempts})", border_style="yellow"))

                repaired_exec = sandbox.execute(repaired_raw)
                repaired_rewards = reward_engine.compute(repaired_exec)

                repair_table = Table(title=f"Self-Healing Diagnostics (Attempt {attempt}/{max_attempts})")
                repair_table.add_column("Check", style="cyan")
                repair_table.add_column("Result", style="bold")
                repair_table.add_column("Reward Component", style="magenta")

                rep_syn_status = "[green]VALID[/green]" if repaired_exec.is_valid_syntax else f"[red]FAIL: {repaired_exec.syntax_error}[/red]"
                repair_table.add_row("AST Syntax", rep_syn_status, f"{repaired_rewards.syntax_reward:+.2f}")

                if repaired_exec.timed_out:
                    rep_exec_status = "[red]TIMEOUT (>5s)[/red]"
                elif repaired_exec.is_success:
                    rep_exec_status = f"[green]SUCCESS (exit 0 in {repaired_exec.duration_seconds:.2f}s)[/green]"
                else:
                    rep_err_lines = [line.strip() for line in repaired_exec.stderr.splitlines() if line.strip()]
                    rep_summary_err = rep_err_lines[-1] if rep_err_lines else f"exit code {repaired_exec.exit_code}"
                    rep_exec_status = f"[red]ERROR: {rep_summary_err}[/red]"
                repair_table.add_row("Subprocess Execution", rep_exec_status, f"{repaired_rewards.execution_reward:+.2f}")

                rep_test_status = f"{repaired_exec.tests_passed}/{repaired_exec.tests_total} passed" if repaired_exec.tests_total > 0 else "None detected"
                repair_table.add_row("Unit Assertions", rep_test_status, f"{repaired_rewards.test_reward:+.2f}")
                repair_table.add_row("[bold]Total Reward[/bold]", f"[bold green]{repaired_rewards.total_reward:+.2f}[/bold green]", "")
                console.print(repair_table)

                # Log every repair interaction to buffer
                repaired_record = buffer_store.record_interaction(
                    prompt=prompt,
                    generated_code=repaired_cleaned,
                    syntax_valid=repaired_exec.is_valid_syntax,
                    execution_success=repaired_exec.is_success,
                    stdout=repaired_exec.stdout,
                    stderr=repaired_exec.stderr,
                    tests_passed=repaired_exec.tests_passed,
                    tests_total=repaired_exec.tests_total,
                    reward_score=repaired_rewards.total_reward,
                )

                if repaired_exec.is_success:
                    console.print(f"[bold green]Self-repair succeeded on attempt {attempt}/{max_attempts}![/bold green] Reward improved from [red]{rewards.total_reward:+.2f}[/red] to [green]{repaired_rewards.total_reward:+.2f}[/green]")
                    console.print(f"[bold green]Healed interaction logged:[/bold green] ID [dim]{repaired_record.interaction_id[:8]}...[/dim] -> High-margin DPO pair formed.")
                    break
                else:
                    console.print(f"[bold green]Attempt logged:[/bold green] ID [dim]{repaired_record.interaction_id[:8]}...[/dim]")
                    if attempt < max_attempts:
                        console.print(f"[dim yellow]Attempt {attempt} failed. Passing cumulative error history into attempt {attempt + 1}...[/dim yellow]")
                        current_code = repaired_cleaned
                        current_error = repaired_exec.stderr
                        cumulative_errors.append(repaired_exec.stderr.strip())
                    else:
                        console.print(f"[yellow]Self-healing completed {max_attempts} attempts without full assertion pass. All telemetry preserved in buffer.[/yellow]")

    unretrained = buffer_store.get_unretrained_count()
    successful = buffer_store.get_unretrained_successful_count()
    console.print(f"[cyan]Buffer Progress:[/cyan] [bold magenta]{unretrained}/{settings.retrain_threshold}[/bold magenta] unretrained interactions logged ([bold green]{successful} verified positive[/bold green]).")

    # 6. Check Retraining Trigger
    if unretrained >= settings.retrain_threshold:
        if successful >= 1:
            console.print(Panel(
                f"[bold yellow]Retraining Trigger Reached ({unretrained}/{settings.retrain_threshold} collected, {successful} verified positive)![/bold yellow]\n"
                "Initiating autonomous headless retraining cycle...",
                border_style="yellow"
            ))
            success = orchestrator.run_retraining_cycle()
            if success:
                console.print("[bold green]Retraining cycle completed! Model hot-swapped successfully.[/bold green]")
            else:
                console.print("[bold red]Retraining cycle encountered an issue. See logs.[/bold red]")
        else:
            console.print(
                "[dim yellow]Notice: Buffer threshold reached, but no verified passing code solutions exist in buffer yet. "
                "Data collection continues without dispatching ungrounded data to Kaggle.[/dim yellow]"
            )

def main():
    parser = argparse.ArgumentParser(description="CodeGen-RL Interactive Code Generator")
    parser.add_argument("--prompt", type=str, help="Single-shot prompt to execute")
    parser.add_argument("--mock", action="store_true", help="Run with mock Kaggle cloud")
    args = parser.parse_args()

    settings = get_settings()
    if args.mock:
        settings.mock_kaggle = True

    ollama = OllamaManager()
    if not ollama.is_healthy():
        console.print(f"[bold red]Error: Ollama is not running at {settings.ollama_base_url}.[/bold red]")
        console.print("Please start Ollama and try again.")
        sys.exit(1)

    available_models = ollama.list_models()
    if settings.custom_model_alias in available_models or any(m.startswith(f"{settings.custom_model_alias}:") for m in available_models):
        settings.active_model = settings.custom_model_alias

    sandbox = CodeSandbox(settings.sandbox_timeout_seconds)
    reward_engine = RewardEngine()
    buffer_store = BufferStore()
    generator = CodeGenerator(ollama)
    orchestrator = RetrainingOrchestrator(mock=settings.mock_kaggle)

    display_banner(settings, buffer_store)

    if args.prompt:
        process_interaction(
            args.prompt, generator, sandbox, reward_engine, buffer_store, orchestrator, settings
        )
        return

    console.print("[bold green]Ready for your coding prompts![/bold green] (type 'exit' or 'quit' to quit)\n")
    while True:
        try:
            user_input = console.input("[bold cyan]Prompt > [/bold cyan]").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                console.print("[yellow]Exiting CodeGen-RL. Goodbye![/yellow]")
                break
            process_interaction(
                user_input, generator, sandbox, reward_engine, buffer_store, orchestrator, settings
            )
            console.print()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Session ended.[/yellow]")
            break

if __name__ == "__main__":
    main()
