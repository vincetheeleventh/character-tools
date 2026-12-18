"""
Shared Gemini API client for image generation and captioning.

Handles client initialisation, retries, and rate limiting.
"""

from __future__ import annotations

import os
import time
from io import BytesIO
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from rich.console import Console

console = Console()

# ---------------------------------------------------------------------------
# Client management
# ---------------------------------------------------------------------------

_client: Optional[genai.Client] = None


def get_client() -> genai.Client:
    """
    Get or create the Gemini API client.
    Loads API key from .env or environment variable.
    """
    global _client
    if _client is not None:
        return _client

    # Try loading .env from current dir and parents
    load_dotenv()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        console.print(
            "[bold red]ERROR:[/bold red] GEMINI_API_KEY not found.\n"
            "Set it in your .env file or as an environment variable.\n"
            "Get a key at: https://aistudio.google.com/apikey"
        )
        raise SystemExit(1)

    _client = genai.Client(api_key=api_key)
    return _client


# ---------------------------------------------------------------------------
# Image generation (Nano Banana Pro)
# ---------------------------------------------------------------------------


def generate_image(
    prompt: str,
    reference_images: Optional[list[Image.Image]] = None,
    model: str = "gemini-3-pro-image-preview",
    max_retries: int = 3,
    retry_delay: float = 5.0,
) -> Optional[Image.Image]:
    """
    Generate an image using Nano Banana Pro (or specified model).

    Args:
        prompt: Text prompt describing the desired image.
        reference_images: Optional list of PIL images to use as references.
        model: Gemini model to use for generation.
        max_retries: Number of retries on failure.
        retry_delay: Seconds to wait between retries.

    Returns:
        Generated PIL Image, or None if generation failed.
    """
    client = get_client()

    # Build the content parts
    contents: list = []

    # Add reference images first
    if reference_images:
        for ref_img in reference_images:
            contents.append(ref_img)

    # Add the text prompt
    contents.append(prompt)

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
            )

            # Extract image from response
            if response and response.candidates:
                for part in response.candidates[0].content.parts:
                    if part.inline_data is not None:
                        image_data = part.inline_data.data
                        return Image.open(BytesIO(image_data))

            console.print(
                f"[yellow]No image in response (attempt {attempt + 1}/{max_retries})[/yellow]"
            )

        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                wait = retry_delay * (attempt + 1)
                console.print(
                    f"[yellow]Rate limited. Waiting {wait:.0f}s "
                    f"(attempt {attempt + 1}/{max_retries})...[/yellow]"
                )
                time.sleep(wait)
            elif "SAFETY" in error_msg.upper() or "BLOCKED" in error_msg.upper():
                console.print(
                    f"[red]Content blocked by safety filter. "
                    f"Skipping this prompt.[/red]"
                )
                return None
            else:
                console.print(
                    f"[red]Generation error (attempt {attempt + 1}/{max_retries}): "
                    f"{error_msg}[/red]"
                )
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)

    console.print("[red]All retries exhausted for image generation.[/red]")
    return None


# ---------------------------------------------------------------------------
# Image captioning
# ---------------------------------------------------------------------------


def caption_image(
    image: Image.Image,
    trigger_word: str,
    style_prompt: str = "",
    model: str = "gemini-2.5-flash",
    max_retries: int = 3,
    retry_delay: float = 3.0,
) -> Optional[str]:
    """
    Generate a detailed caption for an image using Gemini.

    Args:
        image: PIL Image to caption.
        trigger_word: Character trigger word to prepend.
        style_prompt: Optional additional instructions for captioning style.
        model: Gemini model to use (text model, not image gen).
        max_retries: Number of retries on failure.
        retry_delay: Seconds between retries.

    Returns:
        Caption string starting with the trigger word, or None on failure.
    """
    client = get_client()

    base_prompt = (
        f"Write a caption for this image to be used as LoRA training data. "
        f"Start with '{trigger_word}', then describe ONLY: "
        f"the pose and body language, shot framing (close-up, medium, wide, etc.), "
        f"camera angle (eye level, low angle, bird's eye, dutch angle, etc.), "
        f"lighting (soft, dramatic, backlit, golden hour, etc.), "
        f"and the setting or background (urban street, studio, interior, etc.). "
        f"Do NOT describe the character's appearance, face, hair, skin, outfit, "
        f"clothing, accessories, or any physical features of the subject. "
        f"Be concise and factual. Stay under 40 words total. "
        f"Do NOT use markdown, bullet points, or multiple paragraphs. "
        f"Do NOT start with 'This image shows' or similar meta-descriptions."
    )

    if style_prompt:
        base_prompt += f"\n\nAdditional context about the scene (do not use this to describe the character): {style_prompt}"

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=[image, base_prompt],
            )

            if response and response.text:
                caption = response.text.strip()

                # Ensure it starts with the trigger word
                if not caption.lower().startswith(trigger_word.lower()):
                    caption = f"{trigger_word}, {caption}"

                return caption

        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                wait = retry_delay * (attempt + 1)
                console.print(
                    f"[yellow]Rate limited. Waiting {wait:.0f}s...[/yellow]"
                )
                time.sleep(wait)
            else:
                console.print(
                    f"[red]Captioning error (attempt {attempt + 1}/{max_retries}): "
                    f"{error_msg}[/red]"
                )
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)

    console.print("[red]All retries exhausted for captioning.[/red]")
    return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_seed_images(seed_dir: str | Path) -> list[Image.Image]:
    """Load all images from the seed directory."""
    from core.dataset import IMAGE_EXTENSIONS

    seed_dir = Path(seed_dir)
    images = []

    if not seed_dir.exists():
        console.print(f"[red]Seed directory not found: {seed_dir}[/red]")
        return images

    for img_path in sorted(seed_dir.iterdir()):
        if img_path.suffix.lower() in IMAGE_EXTENSIONS:
            try:
                img = Image.open(img_path)
                img.load()  # Force load into memory
                images.append(img)
                console.print(f"  [dim]Loaded seed: {img_path.name}[/dim]")
            except Exception as e:
                console.print(
                    f"  [yellow]Skipped {img_path.name}: {e}[/yellow]"
                )

    return images
