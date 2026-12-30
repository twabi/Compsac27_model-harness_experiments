"""
Command-line interface for the harness experiments on the NetAgentBench core.

Only the multi-turn `run-task` command is kept from the original NetAgentBench CLI;
the legacy single-turn commands, LLM testees and experiment sweeps were left behind.
"""
import click
import logging
import json
import sys

from benchmark.models.task import TaskDefinition

logger = logging.getLogger(__name__)

@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable detailed logging")
@click.option("-q", "--quiet", is_flag=True, help="Suppress non-error output")
def main(verbose, quiet):
    """Network Configuration Benchmark CLI."""
    if verbose:
        logging.basicConfig(level=logging.DEBUG)
    elif quiet:
        logging.basicConfig(level=logging.ERROR)
    else:
        logging.basicConfig(level=logging.INFO)



@main.command()
@click.argument("task_file", type=click.Path(exists=True))
@click.option("--dagent-endpoint", default=None, help="Dagent HTTP endpoint to trigger (e.g., http://localhost:8000)")
@click.option("--provider", default="openai", help="LLM provider: openai, anthropic, gemini, ollama, openrouter (default: openai)")
@click.option("--model", default=None, help="Model name (e.g., gpt-4o, gemini-2.0-flash, claude-3-5-sonnet)")
@click.option("--agent-mode", type=click.Choice(["single", "multi"]), default="single", help="Agent mode: single (one agent) or multi (multi-agent)")
@click.option("--structure", type=click.Choice(["sequential", "concurrent", "debate", "group_chat", "adaptive"]), default="sequential", help="Multi-agent structure (only for --agent-mode multi)")
@click.option("--turn-limit", type=int, default=50, help="Max config commands (default: 50)")
@click.option("--time-limit", type=float, default=600.0, help="Max session time in seconds (default: 600)")
@click.option("--output-dir", type=click.Path(), help="Custom output directory for results")
@click.option("--wait-for-submit", is_flag=True, help="Wait for agent to call submit (manual mode)")
@click.option("--provider-host", help="Host URL for provider (e.g., http://oai:11434)")
@click.option("--mcp-host", default="localhost", help="Host address for the local MCP server (e.g., your local IP if dagent is remote)")
@click.option("--context-length", type=int, default=120000, help="Context window for Ollama models (default: 120000)")
@click.option("--verbose", "-v", is_flag=True, help="Print each agent action as it executes")
@click.option("--human", is_flag=True, help="Interactive human shell (solve task yourself)")
@click.option("--feedback-arm", type=click.Choice(["blind", "declared", "feedback", "placebo"]), default=None, help="Property-guidance experiment arm (default: legacy behavior)")
@click.option("--reveal-snapshots", is_flag=True, help="Log per-check property eval snapshots (Reveal subset)")
def run_task(task_file, dagent_endpoint, provider, model, provider_host, mcp_host, context_length, agent_mode, structure, turn_limit, time_limit, output_dir, wait_for_submit, verbose, human, feedback_arm, reveal_snapshots):
    """
    Run a single task file in multi-turn interactive mode.
    
    This command provisions the lab, starts an MCP server, and runs
    the interactive benchmark controller for a specific task.
    
    Examples:
    
        \\b
        # Run with dagent using single-agent (default)
        benchmark run-task tasks/task.json --dagent-endpoint http://localhost:8000
        
        \\b
        # Run with multi-agent sequential pattern
        benchmark run-task tasks/task.json --dagent-endpoint http://localhost:8000 --agent-mode multi --structure sequential
        
        \\b
        # Run with Gemini and multi-agent debate pattern
        benchmark run-task tasks/task.json --dagent-endpoint http://localhost:8000 --provider gemini --model gemini-2.5-pro --agent-mode multi --structure debate
        
        \\b
        # Run with custom limits
        benchmark run-task tasks/task.json --dagent-endpoint http://localhost:8000 --turn-limit 20 --time-limit 120
        
        \\b
        # Wait for external agent (manual mode)
        benchmark run-task tasks/task.json --wait-for-submit

        \\b
        # Interactive human mode (solve the task yourself)
        benchmark run-task tasks/multi_turn_v2/ccna_rip_routing_basic.json --human
    """
    if human and dagent_endpoint:
        raise click.ClickException("--human cannot be used with --dagent-endpoint")

    try:
        from benchmark.interactive_controller import InteractiveBenchmarkController
        from benchmark.storage import ResultsStorage

        # Load task
        with open(task_file, "r") as f:
            task_data = json.load(f)
        task = TaskDefinition(**task_data)

        # Build testee_id based on provider/model/mode/structure or human prompt
        if human:
            testee_id = click.prompt("Enter your testee ID", type=str).strip()
            if not testee_id:
                raise click.ClickException("Testee ID cannot be empty")
            testee_type = "human"
        elif dagent_endpoint:
            mode_suffix = "multi" if agent_mode == "multi" else "single"
            if agent_mode == "multi":
                mode_suffix = f"multi_{structure}"
            if model:
                safe_model = (
                    model.replace("-", "").replace(".", "").replace("/", "").replace(":", "")
                )
                testee_id = f"{provider}_{safe_model}_{mode_suffix}"
            else:
                testee_id = f"{provider}_default_{mode_suffix}"
            testee_type = "dagent"
        else:
            testee_id = "manual_agent"
            testee_type = "manual"

        if not human:
            click.echo(f"\n{'='*80}")
            click.echo(f"Multi-Turn Task: {task.task_id}")
            click.echo(f"{'='*80}")
            click.echo(f"Description: {task.description}")
            click.echo(f"Nodes: {len(task.topology.nodes)}")
            click.echo(f"Properties: {len(task.intent.properties)}")
            click.echo(f"Turn Limit: {turn_limit}")
            click.echo(f"Time Limit: {time_limit}s")
            if dagent_endpoint:
                click.echo(f"Dagent Endpoint: {dagent_endpoint}")
                click.echo(f"Provider: {provider}")
                click.echo(f"Model: {model or '(default)'}")
                click.echo(f"Agent Mode: {agent_mode}")
                if agent_mode == "multi":
                    click.echo(f"Structure: {structure}")
            else:
                click.echo(f"Wait for Submit: {wait_for_submit}")
            click.echo(f"{'='*80}\n")

        controller = InteractiveBenchmarkController()
        storage = ResultsStorage(base_dir=output_dir) if output_dir else ResultsStorage()

        result = controller.run_interactive(
            task=task,
            testee_id=testee_id,
            testee_type=testee_type,
            model_name=model,
            turn_limit=turn_limit,
            time_limit=time_limit,
            wait_for_submit=wait_for_submit if not human else False,
            dagent_endpoint=dagent_endpoint,
            dagent_provider=provider,
            dagent_model=model,
            dagent_host=provider_host,
            dagent_mode=agent_mode,
            dagent_structure=structure,
            context_length=context_length,
            mcp_host=mcp_host,
            verbose=verbose,
            interactive_human=human,
            feedback_arm=feedback_arm,
            reveal_snapshots=reveal_snapshots,
        )

        if result is None:
            click.echo("\nSession aborted. No results saved.")
            return

        storage.save_result(result)

        # Auto-update leaderboards if they exist
        try:
            manager = storage.get_leaderboard_manager()
            if manager.list_leaderboard_ids():
                updated = manager.add_single_result(result)
                manager.save_leaderboards()
                if updated:
                    click.echo(f"\nUpdated {len(updated)} leaderboards")
        except Exception as lb_err:
            logger.debug(f"Leaderboard update skipped: {lb_err}")

        # Display summary
        if human:
            from benchmark.human_shell import render_results

            render_results(result)
        else:
            click.echo(f"\n{'='*80}")
            click.echo("Multi-Turn Result")
            click.echo(f"{'='*80}")
            click.echo(f"Task: {result.task_id}")
            click.echo(f"Success: {result.success}")
            click.echo(f"Final Score: {result.scoring.final_score:.3f}")
            click.echo(f"Run ID: {result.run_id}")
            click.echo(f"Provision Time: {result.metrics.infrastructure_provision_time:.2f}s")
            click.echo(f"Total Time: {result.metrics.total_time:.2f}s")

        click.echo(f"\nResults saved to: {storage.base_dir / 'runs' / result.run_id}.json")

        if not result.success:
            sys.exit(1)

    except Exception as e:
        logger.error(f"Multi-turn benchmark failed: {e}")
        click.echo(f"Error: {e}", err=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)



if __name__ == "__main__":
    main()
