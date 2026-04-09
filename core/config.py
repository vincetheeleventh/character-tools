"""
Project configuration management.

Reads/writes project.toml files that hold all shared state for a character
training project: trigger word, character description, model preferences, etc.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional

import tomli_w

from rich.console import Console
from rich.prompt import Prompt, IntPrompt, Confirm

console = Console()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_FILENAME = "project.toml"

DEFAULT_GEN_MODEL = "gemini-3-pro-image-preview"       # Nano Banana Pro
DEFAULT_CAPTION_MODEL = "gemini-2.5-flash"              # Fast text model
DEFAULT_BASE_MODEL = "black-forest-labs/FLUX.1-dev"
DEFAULT_RANK = 16
DEFAULT_STEPS = 1500
DEFAULT_GEN_COUNT = 30

# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CharacterConfig:
    trigger_word: str = ""
    description: str = ""


@dataclass
class GenerationConfig:
    model: str = DEFAULT_GEN_MODEL
    count: int = DEFAULT_GEN_COUNT


@dataclass
class CaptionConfig:
    model: str = DEFAULT_CAPTION_MODEL


@dataclass
class TrainingConfig:
    base_model: str = DEFAULT_BASE_MODEL
    rank: int = DEFAULT_RANK
    steps: int = DEFAULT_STEPS
    backend: str = "local"  # "local" or "runpod"
    learning_rate: float = 1e-4
    resolution: int = 1024


@dataclass
class RunPodConfig:
    api_key_env: str = "RUNPOD_API_KEY"
    endpoint_id: str = ""
    template_id: str = ""


@dataclass
class ProjectConfig:
    """Root configuration for a character training project."""
    character: CharacterConfig = field(default_factory=CharacterConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    caption: CaptionConfig = field(default_factory=CaptionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    runpod: RunPodConfig = field(default_factory=RunPodConfig)


# ---------------------------------------------------------------------------
# TOML I/O
# ---------------------------------------------------------------------------


def _dataclass_to_dict(obj: object) -> dict:
    """Recursively convert a dataclass to a dict for TOML serialisation."""
    result = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        if hasattr(value, "__dataclass_fields__"):
            result[f.name] = _dataclass_to_dict(value)
        else:
            result[f.name] = value
    return result


def _dict_to_dataclass(cls, data: dict):
    """Recursively populate a dataclass from a dict."""
    kwargs = {}
    for f in fields(cls):
        if f.name in data:
            value = data[f.name]
            # If the field type is itself a dataclass, recurse
            if hasattr(f.default_factory, "__dataclass_fields__") if callable(getattr(f, "default_factory", None)) else False:
                kwargs[f.name] = _dict_to_dataclass(f.default_factory, value)
            elif hasattr(f.type, "__dataclass_fields__") if isinstance(f.type, type) else False:
                kwargs[f.name] = _dict_to_dataclass(f.type, value)
            else:
                # Try to resolve the type from the class annotations
                field_type = cls.__dataclass_fields__[f.name].type
                if isinstance(field_type, str):
                    # Resolve string annotations
                    field_type = eval(field_type, sys.modules[cls.__module__].__dict__)
                if isinstance(field_type, type) and hasattr(field_type, "__dataclass_fields__"):
                    kwargs[f.name] = _dict_to_dataclass(field_type, value)
                else:
                    kwargs[f.name] = value
    return cls(**kwargs)


def load_project(project_dir: str | Path) -> ProjectConfig:
    """
    Load project.toml from the given directory.
    Returns a default ProjectConfig if the file doesn't exist.
    """
    project_dir = Path(project_dir)
    config_path = project_dir / PROJECT_FILENAME

    if not config_path.exists():
        console.print(
            f"[yellow]No {PROJECT_FILENAME} found in {project_dir}. "
            f"Starting with defaults.[/yellow]"
        )
        return ProjectConfig()

    # Python 3.11+ has tomllib in stdlib
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    with open(config_path, "rb") as f:
        data = tomllib.load(f)

    return _dict_to_dataclass(ProjectConfig, data)


def save_project(project_dir: str | Path, config: ProjectConfig) -> Path:
    """Write the ProjectConfig back to project.toml."""
    project_dir = Path(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    config_path = project_dir / PROJECT_FILENAME

    data = _dataclass_to_dict(config)

    with open(config_path, "wb") as f:
        tomli_w.dump(data, f)

    console.print(f"[green]Saved config to {config_path}[/green]")
    return config_path


# ---------------------------------------------------------------------------
# Interactive prompts for missing config
# ---------------------------------------------------------------------------


def ensure_trigger_word(config: ProjectConfig) -> str:
    """Prompt for trigger word if not set. Returns the trigger word."""
    if not config.character.trigger_word:
        config.character.trigger_word = Prompt.ask(
            "[bold cyan]Enter the character's trigger word[/bold cyan]",
            default="sks",
        ).strip().lower().replace(" ", "_")
    return config.character.trigger_word


def ensure_character_description(config: ProjectConfig) -> str:
    """Prompt for character description if not set."""
    if not config.character.description:
        config.character.description = Prompt.ask(
            "[bold cyan]Enter a description of the character[/bold cyan]\n"
            "[dim](e.g. 'A woman with bright red curly hair and green eyes')[/dim]",
        ).strip()
    return config.character.description


def ensure_generation_count(config: ProjectConfig) -> int:
    """Prompt for image count if using default."""
    return config.generation.count


def prompt_training_backend(config: ProjectConfig) -> str:
    """Ask user whether to train locally or on RunPod."""
    if config.training.backend not in ("local", "runpod"):
        config.training.backend = Prompt.ask(
            "[bold cyan]Training backend[/bold cyan]",
            choices=["local", "runpod"],
            default="local",
        )
    return config.training.backend


# ---------------------------------------------------------------------------
# Directory structure helpers
# ---------------------------------------------------------------------------


def ensure_project_dirs(project_dir: str | Path) -> dict[str, Path]:
    """Create the standard project directory structure. Returns paths."""
    project_dir = Path(project_dir)
    dirs = {
        "root": project_dir,
        "seed": project_dir / "seed",
        "dataset": project_dir / "dataset",
        "output": project_dir / "output",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs
