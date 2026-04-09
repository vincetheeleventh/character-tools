"""
RunPod remote training runner.

Uploads dataset and triggers LoRA training on RunPod infrastructure.
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from io import BytesIO
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from core.config import ProjectConfig
from tools.train_lora.config_builder import build_config

console = Console()


def _get_runpod_client():
    """Get the RunPod client, initialised with API key."""
    load_dotenv()

    api_key = os.environ.get("RUNPOD_API_KEY")
    if not api_key:
        console.print(
            "[bold red]ERROR:[/bold red] RUNPOD_API_KEY not found.\n"
            "Set it in your .env file or as an environment variable.\n"
            "Get a key at: https://www.runpod.io/console/user/settings"
        )
        raise SystemExit(1)

    import runpod
    runpod.api_key = api_key
    return runpod


def _zip_dataset(dataset_dir: Path) -> bytes:
    """Zip the dataset directory into a bytes buffer."""
    buffer = BytesIO()

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(dataset_dir.iterdir()):
            if file_path.is_file():
                zf.write(file_path, file_path.name)

    buffer.seek(0)
    return buffer.getvalue()


def run_remote(
    project_dir: Path,
    config: ProjectConfig,
) -> bool:
    """
    Run LoRA training on RunPod.

    This creates a serverless job that:
    1. Downloads the dataset
    2. Runs Ostris AI Toolkit training
    3. Uploads the resulting LoRA

    Args:
        project_dir: Root project directory.
        config: Project configuration.

    Returns:
        True if training completed successfully.
    """
    rp = _get_runpod_client()
    endpoint_id = config.runpod.endpoint_id

    if not endpoint_id:
        console.print(
            "[bold red]No RunPod endpoint configured![/bold red]\n\n"
            "To use RunPod training, you need to:\n"
            "  1. Create a RunPod serverless endpoint with the AI Toolkit Docker image\n"
            "  2. Set the endpoint ID in project.toml:\n"
            "     [runpod]\n"
            '     endpoint_id = "your-endpoint-id"\n\n'
            "See: https://docs.runpod.io/serverless/overview\n"
        )
        return False

    # Generate training config
    config_path = build_config(project_dir, config)

    # Read the training config
    with open(config_path, "r", encoding="utf-8") as f:
        training_yaml = f.read()

    # Prepare the dataset
    dataset_dir = project_dir / "dataset"
    console.print("[bold]Preparing dataset for upload...[/bold]")
    dataset_zip = _zip_dataset(dataset_dir)
    console.print(f"[dim]Dataset size: {len(dataset_zip) / 1024 / 1024:.1f} MB[/dim]")

    # Submit the job
    console.print("\n[bold]Submitting training job to RunPod...[/bold]")

    import base64
    payload = {
        "input": {
            "action": "train_lora",
            "config_yaml": training_yaml,
            "dataset_b64": base64.b64encode(dataset_zip).decode("ascii"),
            "trigger_word": config.character.trigger_word,
        }
    }

    try:
        endpoint = rp.Endpoint(endpoint_id)
        run_request = endpoint.run(payload)

        job_id = run_request.job_id if hasattr(run_request, 'job_id') else str(run_request)
        console.print(f"[green]Job submitted! ID: {job_id}[/green]")

        # Poll for completion
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Training in progress...", total=None)

            while True:
                status = run_request.status()

                if status == "COMPLETED":
                    progress.update(task, description="[green]Training complete![/green]")
                    break
                elif status in ("FAILED", "CANCELLED", "TIMED_OUT"):
                    progress.update(
                        task,
                        description=f"[red]Training {status.lower()}[/red]",
                    )
                    console.print(f"[red]Job ended with status: {status}[/red]")
                    return False

                progress.update(
                    task,
                    description=f"[cyan]Status: {status}...[/cyan]",
                )
                time.sleep(15)

        # Retrieve output
        output = run_request.output()

        if output and isinstance(output, dict):
            # If the output contains a download URL for the LoRA
            if "lora_url" in output:
                console.print(f"[green]LoRA available at: {output['lora_url']}[/green]")
            if "lora_b64" in output:
                # Save directly from base64 response
                import base64
                lora_data = base64.b64decode(output["lora_b64"])
                output_dir = project_dir / "output"
                output_dir.mkdir(parents=True, exist_ok=True)
                lora_path = output_dir / f"{config.character.trigger_word}_lora.safetensors"
                lora_path.write_bytes(lora_data)
                console.print(f"[green]LoRA saved to: {lora_path}[/green]")

            console.print(f"\n[dim]Full output: {json.dumps(output, indent=2)}[/dim]")

        console.print("\n[bold green]✓ RunPod training completed![/bold green]")
        return True

    except Exception as e:
        console.print(f"[bold red]RunPod error: {e}[/bold red]")
        return False
