"""
Image generation loop.

Takes seed images + prompt combos and generates training data via Nano Banana Pro.
"""

from __future__ import annotations

from pathlib import Path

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
from core.dataset import get_next_filepath
from core.gemini import generate_image, load_seed_images
from tools.generate_dataset.prompt_matrix import PromptCombo

console = Console()


def run_generation(
    project_dir: Path,
    config: ProjectConfig,
    combos: list[PromptCombo],
) -> int:
    """
    Generate images from seed references using the prompt matrix.

    Args:
        project_dir: Root project directory.
        config: Project configuration.
        combos: List of prompt combinations to generate.

    Returns:
        Number of successfully generated images.
    """
    seed_dir = project_dir / "seed"
    dataset_dir = project_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    trigger_word = config.character.trigger_word
    char_desc = config.character.description
    model = config.generation.model

    # Load seed images
    console.print("\n[bold]Loading seed images...[/bold]")
    seed_images = load_seed_images(seed_dir)

    if not seed_images:
        console.print(
            f"[bold red]No seed images found in {seed_dir}[/bold red]\n"
            f"Add 2-4 reference images to {seed_dir} and try again."
        )
        return 0

    console.print(
        f"[green]Loaded {len(seed_images)} seed image(s)[/green]\n"
        f"[dim]Model: {model}[/dim]\n"
        f"[dim]Trigger word: {trigger_word}[/dim]\n"
        f"[dim]Generating {len(combos)} images...[/dim]\n"
    )

    success_count = 0
    skip_count = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Generating", total=len(combos))

        for i, combo in enumerate(combos):
            # Build the prompt
            gen_prompt = combo.to_prompt(trigger_word, char_desc)
            caption_text = combo.to_caption(trigger_word, char_desc)

            progress.update(
                task,
                description=f"[cyan]{combo.pose} / {combo.framing}[/cyan]",
            )

            # Generate the image
            image = generate_image(
                prompt=gen_prompt,
                reference_images=seed_images,
                model=model,
            )

            if image is None:
                skip_count += 1
                progress.advance(task)
                continue

            # Save image and caption
            image_path, caption_path, idx = get_next_filepath(
                dataset_dir, trigger_word, ".png",
            )

            image.save(str(image_path), "PNG")
            caption_path.write_text(caption_text, encoding="utf-8")

            success_count += 1
            progress.advance(task)

    # Summary
    console.print(f"\n[bold green]✓ Generated {success_count} images[/bold green]")
    if skip_count:
        console.print(f"[yellow]  Skipped {skip_count} (blocked/failed)[/yellow]")
    console.print(f"[dim]  Saved to {dataset_dir}[/dim]")

    return success_count
