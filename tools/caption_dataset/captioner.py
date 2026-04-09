"""
Image captioning logic.

Scans the dataset for images without captions and generates them using Gemini.
Also handles renaming files to conform to the naming convention.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    MofNCompleteColumn,
    TimeRemainingColumn,
)

from core.config import ProjectConfig
from core.dataset import (
    scan_dataset,
    rename_to_convention,
    count_stats,
    DatasetEntry,
)
from core.gemini import caption_image

console = Console()


def caption_uncaptioned(
    dataset_dir: Path,
    config: ProjectConfig,
) -> int:
    """
    Find images without captions and generate captions using Gemini.

    Args:
        dataset_dir: Path to the dataset directory.
        config: Project configuration.

    Returns:
        Number of captions successfully generated.
    """
    trigger_word = config.character.trigger_word
    char_desc = config.character.description
    model = config.caption.model

    # Scan for uncaptioned images
    entries = scan_dataset(dataset_dir, trigger_word)
    uncaptioned = [e for e in entries if not e.has_caption]

    if not uncaptioned:
        console.print("[green]All images already have captions! ✓[/green]")
        return 0

    console.print(
        f"\n[bold]Found {len(uncaptioned)} image(s) without captions[/bold]"
    )
    console.print(f"[dim]Using model: {model}[/dim]\n")

    success_count = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Captioning", total=len(uncaptioned))

        for entry in uncaptioned:
            progress.update(
                task,
                description=f"[cyan]{entry.image_path.name}[/cyan]",
            )

            try:
                # Load the image
                img = Image.open(entry.image_path)
                img.load()

                # Generate caption
                caption = caption_image(
                    image=img,
                    trigger_word=trigger_word,
                    style_prompt=char_desc,
                    model=model,
                )

                if caption:
                    # Write caption file
                    caption_path = entry.image_path.with_suffix(".txt")
                    caption_path.write_text(caption, encoding="utf-8")
                    success_count += 1
                else:
                    console.print(
                        f"  [yellow]Failed to caption {entry.image_path.name}[/yellow]"
                    )

            except Exception as e:
                console.print(
                    f"  [red]Error processing {entry.image_path.name}: {e}[/red]"
                )

            progress.advance(task)

    return success_count


def enforce_naming(
    dataset_dir: Path,
    trigger_word: str,
    dry_run: bool = False,
) -> int:
    """
    Rename files that don't conform to the triggerword_## convention.

    Args:
        dataset_dir: Path to the dataset directory.
        trigger_word: Trigger word to use in filenames.
        dry_run: If True, show what would be renamed without doing it.

    Returns:
        Number of files renamed.
    """
    entries = scan_dataset(dataset_dir, trigger_word)
    non_conforming = [e for e in entries if not e.conforms_to_naming]

    if not non_conforming:
        console.print("[green]All files already follow naming convention! ✓[/green]")
        return 0

    action = "Would rename" if dry_run else "Renaming"
    console.print(
        f"\n[bold]{action} {len(non_conforming)} file(s) "
        f"to {trigger_word}_## convention:[/bold]"
    )

    renames = rename_to_convention(dataset_dir, trigger_word, dry_run=dry_run)

    if dry_run:
        for old, new in renames:
            console.print(f"  [dim]{old.name}[/dim] → [yellow]{new.name}[/yellow]")

    return len(non_conforming)
