"""
Dataset Generator — CLI entry point.

Generate additional training data from 2-4 seed images using Nano Banana Pro.

Usage:
    python -m tools.generate_dataset --project-dir ./my_character
    python -m tools.generate_dataset --project-dir ./my_character --count 50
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
    DEFAULT_GEN_COUNT,
)
from core.dataset import count_stats
from tools.generate_dataset.prompt_matrix import (
    generate_combos,
    get_total_possible_combos,
)
from tools.generate_dataset.generator import run_generation

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Generate training dataset from seed images using Nano Banana Pro",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m tools.generate_dataset --project-dir ./my_character\n"
            "  python -m tools.generate_dataset --project-dir ./my_character --count 50\n"
            "  python -m tools.generate_dataset --project-dir ./my_character --mode sequential\n"
        ),
    )
    parser.add_argument(
        "--project-dir",
        type=str,
        required=True,
        help="Path to the project directory (contains seed/, dataset/, etc.)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help=f"Number of images to generate (default: {DEFAULT_GEN_COUNT})",
    )
    parser.add_argument(
        "--mode",
        choices=["random", "sequential"],
        default="random",
        help="Prompt combination mode: random sampling or sequential enumeration",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible prompt selection",
    )

    args = parser.parse_args()
    project_dir = Path(args.project_dir).resolve()

    # Header
    console.print(Panel(
        "[bold]🎨 Dataset Generator[/bold]\n"
        "[dim]Generate training data from seed images using Nano Banana Pro[/dim]",
        border_style="cyan",
    ))

    # Ensure directory structure
    dirs = ensure_project_dirs(project_dir)

    # Load or create config
    config = load_project(project_dir)

    # Interactive prompts for missing config
    trigger_word = ensure_trigger_word(config)
    char_desc = ensure_character_description(config)

    # Override count from CLI if provided
    if args.count is not None:
        config.generation.count = args.count

    # Save config with any new values
    save_project(project_dir, config)

    # Show current state
    stats = count_stats(dirs["dataset"], trigger_word)

    info_table = Table(show_header=False, border_style="dim")
    info_table.add_column("Key", style="bold")
    info_table.add_column("Value")
    info_table.add_row("Project", str(project_dir))
    info_table.add_row("Trigger word", trigger_word)
    info_table.add_row("Description", char_desc[:60] + "..." if len(char_desc) > 60 else char_desc)
    info_table.add_row("Model", config.generation.model)
    info_table.add_row("Images to generate", str(config.generation.count))
    info_table.add_row("Existing dataset images", str(stats["total_images"]))
    info_table.add_row("Total possible combos", f"{get_total_possible_combos():,}")
    console.print(info_table)
    console.print()

    # Generate prompt combos
    combos = generate_combos(
        count=config.generation.count,
        mode=args.mode,
        seed=args.seed,
    )

    # Run generation
    generated = run_generation(project_dir, config, combos)

    # Final stats
    if generated > 0:
        final_stats = count_stats(dirs["dataset"], trigger_word)
        console.print(
            f"\n[bold green]Dataset now has {final_stats['total_images']} images "
            f"({final_stats['with_captions']} captioned)[/bold green]"
        )


if __name__ == "__main__":
    main()
