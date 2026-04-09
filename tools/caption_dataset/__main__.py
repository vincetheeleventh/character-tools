"""
Dataset Captioner — CLI entry point.

Caption training data using Gemini. Handles uncaptioned images and
file naming convention enforcement.

Usage:
    python -m tools.caption_dataset --project-dir ./my_character
    python -m tools.caption_dataset --project-dir ./my_character --rename-only
    python -m tools.caption_dataset --project-dir ./my_character --dry-run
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
)
from core.dataset import count_stats
from tools.caption_dataset.captioner import caption_uncaptioned, enforce_naming

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Caption training images using Gemini and enforce naming conventions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m tools.caption_dataset --project-dir ./my_character\n"
            "  python -m tools.caption_dataset --project-dir ./my_character --rename-only\n"
            "  python -m tools.caption_dataset --project-dir ./my_character --dry-run\n"
        ),
    )
    parser.add_argument(
        "--project-dir",
        type=str,
        required=True,
        help="Path to the project directory",
    )
    parser.add_argument(
        "--rename-only",
        action="store_true",
        help="Only rename files to convention, don't generate captions",
    )
    parser.add_argument(
        "--caption-only",
        action="store_true",
        help="Only generate captions, don't rename files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making changes",
    )

    args = parser.parse_args()
    project_dir = Path(args.project_dir).resolve()

    # Header
    console.print(Panel(
        "[bold]📝 Dataset Captioner[/bold]\n"
        "[dim]Caption images with Gemini and enforce naming conventions[/dim]",
        border_style="magenta",
    ))

    # Ensure directory structure
    dirs = ensure_project_dirs(project_dir)

    # Load config
    config = load_project(project_dir)
    trigger_word = ensure_trigger_word(config)
    char_desc = ensure_character_description(config)

    # Save config with any new values
    save_project(project_dir, config)

    # Show current state
    dataset_dir = dirs["dataset"]
    stats = count_stats(dataset_dir, trigger_word)

    info_table = Table(show_header=False, border_style="dim")
    info_table.add_column("Key", style="bold")
    info_table.add_column("Value")
    info_table.add_row("Project", str(project_dir))
    info_table.add_row("Trigger word", trigger_word)
    info_table.add_row("Total images", str(stats["total_images"]))
    info_table.add_row("With captions", str(stats["with_captions"]))
    info_table.add_row("Without captions", str(stats["without_captions"]))
    info_table.add_row("Conforming names", str(stats["conforming_names"]))
    info_table.add_row("Non-conforming names", str(stats["non_conforming_names"]))
    console.print(info_table)

    if stats["total_images"] == 0:
        console.print(
            "\n[yellow]No images found in dataset directory.[/yellow]\n"
            f"Add images to {dataset_dir} or run the dataset generator first."
        )
        return

    # Step 1: Caption uncaptioned images
    if not args.rename_only:
        if args.dry_run:
            console.print(
                f"\n[bold][DRY RUN] Would caption "
                f"{stats['without_captions']} image(s)[/bold]"
            )
        else:
            captioned = caption_uncaptioned(dataset_dir, config)
            console.print(
                f"\n[green]✓ Captioned {captioned} image(s)[/green]"
            )

    # Step 2: Enforce naming convention
    if not args.caption_only:
        renamed = enforce_naming(dataset_dir, trigger_word, dry_run=args.dry_run)
        if renamed:
            action = "Would rename" if args.dry_run else "Renamed"
            console.print(f"[green]✓ {action} {renamed} file(s)[/green]")

    # Final summary
    if not args.dry_run:
        final_stats = count_stats(dataset_dir, trigger_word)
        console.print(
            f"\n[bold]Dataset: {final_stats['total_images']} images, "
            f"{final_stats['with_captions']} captioned, "
            f"{final_stats['conforming_names']} properly named[/bold]"
        )


if __name__ == "__main__":
    main()
