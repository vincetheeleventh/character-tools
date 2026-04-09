"""
Ostris AI Toolkit YAML configuration builder.

Generates a training config file from the project.toml settings, ready
for use with `python run.py config.yaml`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from rich.console import Console

from core.config import ProjectConfig

console = Console()


def build_config(
    project_dir: Path,
    config: ProjectConfig,
    output_path: Path | None = None,
) -> Path:
    """
    Generate an Ostris AI Toolkit YAML config from project settings.

    Args:
        project_dir: Root project directory.
        config: Project configuration.
        output_path: Where to write the YAML. Defaults to project_dir/training_config.yaml.

    Returns:
        Path to the generated YAML file.
    """
    if output_path is None:
        output_path = project_dir / "training_config.yaml"

    trigger_word = config.character.trigger_word
    dataset_dir = str((project_dir / "dataset").resolve()).replace("\\", "/")
    output_dir = str((project_dir / "output").resolve()).replace("\\", "/")

    training_config: dict[str, Any] = {
        "job": "extension",
        "config": {
            "name": f"{trigger_word}_lora",
            "process": [
                {
                    "type": "sd_trainer",
                    "training_folder": output_dir,
                    "device": "cuda:0",
                    "trigger_word": trigger_word,
                    "network": {
                        "type": "lora",
                        "linear": config.training.rank,
                        "linear_alpha": config.training.rank,
                    },
                    "save": {
                        "dtype": "float16",
                        "save_every": 250,
                        "max_step_saves_to_keep": 4,
                    },
                    "datasets": [
                        {
                            "folder_path": dataset_dir,
                            "caption_ext": "txt",
                            "caption_dropout_rate": 0.05,
                            "shuffle_tokens": False,
                            "cache_latents_to_disk": True,
                            "resolution": [config.training.resolution],
                        }
                    ],
                    "train": {
                        "batch_size": 1,
                        "steps": config.training.steps,
                        "gradient_accumulation_steps": 1,
                        "train_unet": True,
                        "train_text_encoder": False,
                        "content_or_style": "balanced",
                        "gradient_checkpointing": True,
                        "noise_scheduler": "flowmatch",
                        "optimizer": "adamw8bit",
                        "lr": config.training.learning_rate,
                        "ema_config": {
                            "use_ema": True,
                            "ema_decay": 0.99,
                        },
                        "dtype": "bf16",
                    },
                    "model": {
                        "name_or_path": config.training.base_model,
                        "is_flux": True,
                        "quantize": True,
                    },
                    "sample": {
                        "sampler": "flowmatch",
                        "sample_every": 250,
                        "width": config.training.resolution,
                        "height": config.training.resolution,
                        "prompts": [
                            f"a photo of {trigger_word}, {config.character.description}, "
                            f"standing naturally, medium shot, natural daylight",
                            f"a photo of {trigger_word}, {config.character.description}, "
                            f"close-up portrait, studio lighting",
                            f"a photo of {trigger_word}, {config.character.description}, "
                            f"full body shot, walking in a city street, golden hour",
                        ],
                        "neg": "",
                        "seed": 42,
                        "walk_seed": True,
                        "guidance_scale": 4,
                        "sample_steps": 20,
                    },
                }
            ],
        },
    }

    # Add low_vram settings for local training
    if config.training.backend == "local":
        process = training_config["config"]["process"][0]
        process["model"]["low_vram"] = True

    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(training_config, f, default_flow_style=False, sort_keys=False)

    console.print(f"[green]Generated training config: {output_path}[/green]")
    return output_path


def validate_config(config_path: Path) -> bool:
    """Basic validation of the generated YAML config."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        # Check required fields
        assert "job" in data, "Missing 'job' field"
        assert "config" in data, "Missing 'config' field"
        assert "process" in data["config"], "Missing 'process' field"
        assert len(data["config"]["process"]) > 0, "Empty process list"

        process = data["config"]["process"][0]
        assert "datasets" in process, "Missing 'datasets' field"
        assert "model" in process, "Missing 'model' field"
        assert "train" in process, "Missing 'train' field"

        console.print("[green]Config validation passed ✓[/green]")
        return True

    except (yaml.YAMLError, AssertionError, KeyError) as e:
        console.print(f"[red]Config validation failed: {e}[/red]")
        return False
