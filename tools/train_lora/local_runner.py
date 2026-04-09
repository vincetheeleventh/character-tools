"""
Local training runner.

Shells out to the Ostris AI Toolkit to run LoRA training locally.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from rich.console import Console
from rich.prompt import Prompt

from core.config import ProjectConfig
from tools.train_lora.config_builder import build_config, validate_config

console = Console()


def find_toolkit() -> Path | None:
    """
    Try to find the Ostris AI Toolkit installation.
    Checks common locations and environment variable.
    """
    import os

    # Check environment variable first
    env_path = os.environ.get("AI_TOOLKIT_PATH")
    if env_path:
        toolkit_path = Path(env_path)
        if (toolkit_path / "run.py").exists():
            return toolkit_path

    # Check common locations
    common_paths = [
        Path.home() / "ai-toolkit",
        Path.home() / "code" / "ai-toolkit",
        Path.home() / "repos" / "ai-toolkit",
        Path.home() / "Documents" / "ai-toolkit",
        Path.cwd() / "ai-toolkit",
    ]

    for p in common_paths:
        if p.exists() and (p / "run.py").exists():
            return p

    return None


def run_local(
    project_dir: Path,
    config: ProjectConfig,
) -> bool:
    """
    Run LoRA training locally using the Ostris AI Toolkit.

    Args:
        project_dir: Root project directory.
        config: Project configuration.

    Returns:
        True if training completed successfully.
    """
    # Find toolkit
    toolkit_path = find_toolkit()

    if toolkit_path is None:
        console.print(
            "[bold red]Ostris AI Toolkit not found![/bold red]\n\n"
            "To install it:\n"
            "  1. git clone https://github.com/ostris/ai-toolkit.git\n"
            "  2. cd ai-toolkit\n"
            "  3. pip install -r requirements.txt\n\n"
            "Then either:\n"
            "  • Set AI_TOOLKIT_PATH environment variable\n"
            "  • Or clone it to ~/ai-toolkit\n"
        )

        custom_path = Prompt.ask(
            "[cyan]Enter path to ai-toolkit (or press Enter to abort)[/cyan]",
            default="",
        )

        if not custom_path:
            return False

        toolkit_path = Path(custom_path)
        if not (toolkit_path / "run.py").exists():
            console.print(f"[red]run.py not found in {toolkit_path}[/red]")
            return False

    console.print(f"[green]Using AI Toolkit at: {toolkit_path}[/green]")

    # Generate training config
    config_path = build_config(project_dir, config)

    # Validate
    if not validate_config(config_path):
        return False

    # Check for GPU
    try:
        import torch
        if not torch.cuda.is_available():
            console.print(
                "[bold yellow]WARNING: No CUDA GPU detected![/bold yellow]\n"
                "Training will be extremely slow or may fail.\n"
            )
    except ImportError:
        console.print(
            "[yellow]PyTorch not found — cannot check GPU availability.[/yellow]"
        )

    # Run training
    console.print(
        "\n[bold]Starting training...[/bold]\n"
        f"[dim]Config: {config_path}[/dim]\n"
        f"[dim]Steps: {config.training.steps}[/dim]\n"
        f"[dim]Rank: {config.training.rank}[/dim]\n"
    )

    run_script = toolkit_path / "run.py"

    try:
        process = subprocess.Popen(
            [sys.executable, str(run_script), str(config_path)],
            cwd=str(toolkit_path),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        # Stream output
        for line in iter(process.stdout.readline, ""):
            console.print(f"  [dim]{line.rstrip()}[/dim]")

        process.wait()

        if process.returncode == 0:
            console.print("\n[bold green]✓ Training completed![/bold green]")
            output_dir = project_dir / "output"
            safetensors = list(output_dir.glob("**/*.safetensors"))
            if safetensors:
                console.print(
                    f"[green]LoRA saved to: {safetensors[-1]}[/green]"
                )
            return True
        else:
            console.print(
                f"\n[bold red]Training failed with exit code {process.returncode}[/bold red]"
            )
            return False

    except FileNotFoundError:
        console.print(f"[red]Could not execute {run_script}[/red]")
        return False
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted by user.[/yellow]")
        if process:
            process.terminate()
        return False
