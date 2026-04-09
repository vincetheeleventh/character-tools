"""
Dataset scanning, naming conventions, and file management.

All tools agree on the dataset directory format:
- Images: triggerword_01.png, triggerword_02.png, ...
- Captions: triggerword_01.txt, triggerword_02.txt, ...
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from rich.console import Console

console = Console()

# Supported image extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass
class DatasetEntry:
    """Represents an image in the dataset, possibly with a caption file."""
    image_path: Path
    caption_path: Optional[Path]  # None if no caption exists
    has_caption: bool
    conforms_to_naming: bool  # True if already named triggerword_##.ext
    index: Optional[int]  # The ## number if naming conforms, else None


def _parse_naming(path: Path, trigger_word: str) -> tuple[bool, Optional[int]]:
    """
    Check if a filename matches the triggerword_## convention.
    Returns (conforms, index).
    """
    stem = path.stem
    pattern = rf"^{re.escape(trigger_word)}_(\d+)$"
    match = re.match(pattern, stem, re.IGNORECASE)
    if match:
        return True, int(match.group(1))
    return False, None


def scan_dataset(dataset_dir: str | Path, trigger_word: str = "") -> list[DatasetEntry]:
    """
    Scan a directory for image files and match them with caption .txt files.

    Args:
        dataset_dir: Path to the dataset directory.
        trigger_word: The trigger word for naming convention checks.
                      If empty, conforms_to_naming will always be False.

    Returns:
        List of DatasetEntry objects, sorted by filename.
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        return []

    entries = []

    for img_path in sorted(dataset_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        # Look for matching caption file
        caption_path = img_path.with_suffix(".txt")
        has_caption = caption_path.exists()

        # Check naming convention
        conforms, index = (False, None)
        if trigger_word:
            conforms, index = _parse_naming(img_path, trigger_word)

        entries.append(DatasetEntry(
            image_path=img_path,
            caption_path=caption_path if has_caption else None,
            has_caption=has_caption,
            conforms_to_naming=conforms,
            index=index,
        ))

    return entries


def next_index(dataset_dir: str | Path, trigger_word: str) -> int:
    """
    Find the next available index number for the naming convention.
    Scans existing files to avoid collisions.
    """
    entries = scan_dataset(dataset_dir, trigger_word)
    used_indices = {e.index for e in entries if e.index is not None}

    idx = 1
    while idx in used_indices:
        idx += 1
    return idx


def get_next_filepath(
    dataset_dir: str | Path,
    trigger_word: str,
    extension: str = ".png",
) -> tuple[Path, Path, int]:
    """
    Get the next available image + caption filepath pair.

    Returns:
        (image_path, caption_path, index)
    """
    dataset_dir = Path(dataset_dir)
    idx = next_index(dataset_dir, trigger_word)
    stem = f"{trigger_word}_{idx:02d}"
    image_path = dataset_dir / f"{stem}{extension}"
    caption_path = dataset_dir / f"{stem}.txt"
    return image_path, caption_path, idx


def rename_to_convention(
    dataset_dir: str | Path,
    trigger_word: str,
    dry_run: bool = False,
) -> list[tuple[Path, Path]]:
    """
    Rename files that don't conform to the triggerword_## naming convention.
    Preserves image-caption pairings.

    Args:
        dataset_dir: Path to the dataset directory.
        trigger_word: The trigger word to use in file names.
        dry_run: If True, return the rename plan without executing it.

    Returns:
        List of (old_path, new_path) tuples for files that were (or would be) renamed.
    """
    dataset_dir = Path(dataset_dir)
    entries = scan_dataset(dataset_dir, trigger_word)

    renames: list[tuple[Path, Path]] = []

    for entry in entries:
        if entry.conforms_to_naming:
            continue

        # Get next available index
        image_path, caption_path, idx = get_next_filepath(
            dataset_dir, trigger_word, entry.image_path.suffix,
        )

        if not dry_run:
            # Rename image
            console.print(
                f"  [dim]{entry.image_path.name}[/dim] → "
                f"[green]{image_path.name}[/green]"
            )
            shutil.move(str(entry.image_path), str(image_path))
            renames.append((entry.image_path, image_path))

            # Rename caption if it exists
            if entry.has_caption and entry.caption_path:
                console.print(
                    f"  [dim]{entry.caption_path.name}[/dim] → "
                    f"[green]{caption_path.name}[/green]"
                )
                shutil.move(str(entry.caption_path), str(caption_path))
                renames.append((entry.caption_path, caption_path))
        else:
            renames.append((entry.image_path, image_path))
            if entry.has_caption and entry.caption_path:
                renames.append((entry.caption_path, caption_path))

    return renames


def count_stats(dataset_dir: str | Path, trigger_word: str = "") -> dict:
    """Get quick stats about the dataset directory."""
    entries = scan_dataset(dataset_dir, trigger_word)
    return {
        "total_images": len(entries),
        "with_captions": sum(1 for e in entries if e.has_caption),
        "without_captions": sum(1 for e in entries if not e.has_caption),
        "conforming_names": sum(1 for e in entries if e.conforms_to_naming),
        "non_conforming_names": sum(1 for e in entries if not e.conforms_to_naming),
    }
