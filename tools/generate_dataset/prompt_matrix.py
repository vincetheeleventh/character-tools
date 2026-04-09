"""
Prompt matrix for dataset generation.

Defines the combinatorial space of poses, framings, angles, and lighting
conditions used to generate diverse training data.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Prompt components
# ---------------------------------------------------------------------------

POSES = [
    "standing naturally",
    "walking",
    "sitting on a chair",
    "sitting on a couch",
    "lying down",
    "arms akimbo",
    "standing with crossed arms",
    "leaning against a wall",
    "kneeling",
    "running",
    "crouching",
    "sitting on the ground",
    "hands in pockets",
    "waving",
    "looking over shoulder",
    "stretching",
    "dancing",
    "jumping",
    "reading a book",
    "holding a cup of coffee",
]

FRAMINGS = [
    "close-up portrait shot",
    "medium shot from the waist up",
    "full body shot",
    "wide establishing shot",
    "side profile view",
    "three-quarter view",
    "bird's eye view from above",
    "low angle looking up",
    "dutch angle tilted shot",
    "back view from behind",
    "over-the-shoulder shot",
    "extreme close-up on face",
    "environmental portrait with surroundings",
    "candid street photography style",
    "oblique angle view",
]

LIGHTINGS = [
    "natural daylight",
    "golden hour warm sunlight",
    "studio lighting with soft shadows",
    "dramatic side lighting",
    "soft diffused overcast lighting",
    "backlit with rim light",
    "neon colored lighting",
    "indoor ambient lighting",
    "flash photography lighting",
    "moonlight nighttime",
    "window light with soft shadows",
    "harsh midday sun with strong shadows",
]

BACKGROUNDS = [
    "in a modern city street",
    "in a cozy living room",
    "in a park with trees",
    "against a plain white background",
    "in a cafe",
    "at the beach",
    "in a library",
    "in a professional studio",
    "in a train station",
    "at sunset on a rooftop",
    "in a garden",
    "in an office",
]


# ---------------------------------------------------------------------------
# Prompt generation
# ---------------------------------------------------------------------------


@dataclass
class PromptCombo:
    """A single combination of generation parameters."""
    pose: str
    framing: str
    lighting: str
    background: str

    def to_prompt(self, trigger_word: str, character_description: str) -> str:
        """Build the full generation prompt."""
        return (
            f"Generate a photorealistic image of {trigger_word}. "
            f"{character_description}. "
            f"The subject is {self.pose}. "
            f"Shot as a {self.framing}. "
            f"{self.lighting}. "
            f"Setting: {self.background}. "
            f"High quality, detailed, sharp focus."
        )

    def to_caption(self, trigger_word: str, character_description: str) -> str:
        """Build the caption that will be saved alongside the image."""
        return (
            f"{trigger_word}, {character_description}, "
            f"{self.pose}, {self.framing}, {self.lighting}, "
            f"{self.background}"
        )


def generate_combos(
    count: int,
    mode: str = "random",
    seed: int | None = None,
) -> list[PromptCombo]:
    """
    Generate prompt combinations.

    Args:
        count: Number of combinations to generate.
        mode: "random" for random sampling, "sequential" for exhaustive iteration.
        seed: Random seed for reproducibility.

    Returns:
        List of PromptCombo objects.
    """
    if mode == "sequential":
        # Exhaustive: cycle through all combos
        combos = []
        for pose in POSES:
            for framing in FRAMINGS:
                for lighting in LIGHTINGS:
                    for background in BACKGROUNDS:
                        combos.append(PromptCombo(
                            pose=pose,
                            framing=framing,
                            lighting=lighting,
                            background=background,
                        ))
        return combos[:count]

    # Random sampling — pick diverse combos
    if seed is not None:
        random.seed(seed)

    combos = []
    used_poses = set()
    used_framings = set()

    for _ in range(count):
        # Prefer variety: try to use each pose/framing at least once
        # before repeating
        available_poses = [p for p in POSES if p not in used_poses] or POSES
        available_framings = [f for f in FRAMINGS if f not in used_framings] or FRAMINGS

        pose = random.choice(available_poses)
        framing = random.choice(available_framings)
        lighting = random.choice(LIGHTINGS)
        background = random.choice(BACKGROUNDS)

        used_poses.add(pose)
        used_framings.add(framing)

        # Reset tracking when all options have been used
        if len(used_poses) >= len(POSES):
            used_poses.clear()
        if len(used_framings) >= len(FRAMINGS):
            used_framings.clear()

        combos.append(PromptCombo(
            pose=pose,
            framing=framing,
            lighting=lighting,
            background=background,
        ))

    return combos


def get_total_possible_combos() -> int:
    """Return the total number of possible prompt combinations."""
    return len(POSES) * len(FRAMINGS) * len(LIGHTINGS) * len(BACKGROUNDS)
