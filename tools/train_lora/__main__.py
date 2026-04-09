"""
LoRA Trainer — CLI entry point.

Train a LoRA using the Ostris AI Toolkit, locally or on RunPod.

Usage:
    python -m tools.train_lora --project-dir ./my_character
    python -m tools.train_lora --project-dir ./my_character --backend runpod
    python -m tools.train_lora --project-dir ./my_character --config-only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Ensure the project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.config import (
    load_project,
    save_project,
    ensure_trigger_word,
    ensure_character_description,
    ensure_project_dirs,
    prompt_training_backend,
)
from core.dataset import count_stats
from tools.train_lora.config_builder import build_config, validate_config

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Train a character LoRA using Ostris AI Toolkit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m tools.train_lora --project-dir ./my_character\n"
            "  python -m tools.train_lora --project-dir ./my_character --backend runpod\n"
            "  python -m tools.train_lora --project-dir ./my_character --config-only\n"
            "  python -m tools.train_lora --project-dir ./my_character --steps 2000 --rank 32\n"
        ),
    )
    parser.add_argument(
        "--project-dir",
        type=str,
        required=True,
        help="Path to the project directory",
    )
    parser.add_argument(
        "--backend",
        choices=["local", "runpod"],
        default=None,
        help="Training backend (default: from project.toml or 'local')",
    )
    parser.add_argument(
        "--config-only",
        action="store_true",
        help="Only generate the training config YAML, don't start training",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Override training steps",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=None,
        help="Override LoRA rank",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate",
    )

    args = parser.parse_args()
    project_dir = Path(args.project_dir).resolve()

    # Header
    console.print(Panel(
        "[bold]🧠 LoRA Trainer[/bold]\n"
        "[dim]Train a character LoRA with Ostris AI Toolkit[/dim]",
        border_style="green",
    ))

    # Ensure directory structure
    dirs = ensure_project_dirs(project_dir)

    # Load config
    config = load_project(project_dir)
    trigger_word = ensure_trigger_word(config)
    char_desc = ensure_character_description(config)

    # Apply CLI overrides
    if args.backend:
        config.training.backend = args.backend
    if args.steps:
        config.training.steps = args.steps
    if args.rank:
        config.training.rank = args.rank
    if args.lr:
        config.training.learning_rate = args.lr

    # Prompt for backend if not set
    backend = prompt_training_backend(config)

    # Save config
    save_project(project_dir, config)

    # Check dataset
    dataset_dir = dirs["dataset"]
    stats = count_stats(dataset_dir, trigger_word)

    info_table = Table(show_header=False, border_style="dim")
    info_table.add_column("Key", style="bold")
    info_table.add_column("Value")
    info_table.add_row("Project", str(project_dir))
    info_table.add_row("Trigger word", trigger_word)
    info_table.add_row("Dataset images", str(stats["total_images"]))
    info_table.add_row("Captioned", str(stats["with_captions"]))
    info_table.add_row("Base model", config.training.base_model)
    info_table.add_row("LoRA rank", str(config.training.rank))
    info_table.add_row("Steps", str(config.training.steps))
    info_table.add_row("Learning rate", str(config.training.learning_rate))
    info_table.add_row("Backend", backend)
    console.print(info_table)

    if stats["total_images"] == 0:
        console.print(
            "\n[bold red]No images in dataset![/bold red]\n"
            "Run the dataset generator or add images manually."
        )
        return

    if stats["without_captions"] > 0:
        console.print(
            f"\n[yellow]Warning: {stats['without_captions']} image(s) "
            f"without captions. Run the captioner first for best results.[/yellow]"
        )

    # Config-only mode
    if args.config_only:
        config_path = build_config(project_dir, config)
        validate_config(config_path)
        console.print(
            f"\n[green]Config written to {config_path}[/green]\n"
            f"Run manually with:\n"
            f"  python run.py {config_path}"
        )
        return

    # Run training
    console.print()
    if backend == "local":
        from tools.train_lora.local_runner import run_local
        success = run_local(project_dir, config)
    else:
        from tools.train_lora.runpod_runner import run_remote
        success = run_remote(project_dir, config)

    if success:
        console.print(
            "\n[bold green]🎉 Training complete![/bold green]\n"
            f"Check {dirs['output']} for your LoRA file."
        )
    else:
        console.print(
            "\n[bold red]Training did not complete successfully.[/bold red]"
        )


if __name__ == "__main__":
    main()
