"""
LoRA Toolbox — pywebview launcher and Python API.

Exposes a clean API to the frontend HTML via the JS bridge.
All filesystem operations, subprocess management, and state scanning
happen here. The frontend is pure UI — it never touches the filesystem directly.

Usage:
    py -3 ui/app.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

# Ensure project root is on path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import webview

from core.config import (
    load_project,
    save_project,
    ensure_project_dirs,
    PROJECT_FILENAME,
    DEFAULT_GEN_MODEL,
    DEFAULT_GEN_COUNT,
    DEFAULT_BASE_MODEL,
    DEFAULT_RANK,
    DEFAULT_STEPS,
)
from core.dataset import count_stats, scan_dataset, IMAGE_EXTENSIONS

UI_DIR = Path(__file__).resolve().parent
HTML_PATH = UI_DIR / "index.html"


# ---------------------------------------------------------------------------
# Python API — exposed to JS via window.pywebview.api.*
# ---------------------------------------------------------------------------

class ToolboxAPI:
    """
    All methods here are available in JS as:
        window.pywebview.api.method_name(args...)
    They return values that become JS Promises.
    """

    def __init__(self):
        self._window: webview.Window | None = None
        self._running_process: subprocess.Popen | None = None

    # -----------------------------------------------------------------------
    # File system dialogs
    # -----------------------------------------------------------------------

    def pick_project_dir(self) -> str | None:
        """Open a native folder picker. Returns the selected path or None."""
        result = self._window.create_file_dialog(webview.FOLDER_DIALOG)
        if result and result[0]:
            return str(Path(result[0]).resolve())
        return None

    def pick_seed_images(self) -> list[str]:
        """Open a native multi-file picker for images."""
        result = self._window.create_file_dialog(
            webview.OPEN_DIALOG,
            allow_multiple=True,
            file_types=("Image Files (*.png;*.jpg;*.jpeg;*.webp;*.bmp)",),
        )
        if result:
            return [str(Path(p).resolve()) for p in result]
        return []

    def pick_images_for_dataset(self) -> list[str]:
        """Open a multi-file picker for importing images directly into dataset/."""
        result = self._window.create_file_dialog(
            webview.OPEN_DIALOG,
            allow_multiple=True,
            file_types=("Image Files (*.png;*.jpg;*.jpeg;*.webp;*.bmp)",),
        )
        if result:
            return [str(Path(p).resolve()) for p in result]
        return []

    def open_in_explorer(self, path: str) -> None:
        """Open a path in Windows Explorer."""
        os.startfile(str(Path(path).resolve()))

    # -----------------------------------------------------------------------
    # Project state
    # -----------------------------------------------------------------------

    def get_project_state(self, project_dir: str) -> dict:
        """
        Scan a project directory and return its current state.
        Includes computed workflow_state so the UI can show smart guidance.
        """
        project_dir = Path(project_dir)
        dirs = ensure_project_dirs(project_dir)

        config = load_project(project_dir)

        seed_images = [
            str(p) for p in sorted(dirs["seed"].iterdir())
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ] if dirs["seed"].exists() else []

        dataset_stats = count_stats(dirs["dataset"], config.character.trigger_word)

        output_files = [
            str(p) for p in sorted(dirs["output"].rglob("*.safetensors"))
        ] if dirs["output"].exists() else []

        # --- Compute a smart workflow state for the UI banner ---
        s = dataset_stats
        if not config.character.trigger_word:
            workflow_state = "no_trigger"
        elif len(seed_images) == 0 and s["total_images"] == 0:
            workflow_state = "empty"
        elif s["total_images"] > 0 and s["without_captions"] > 0:
            workflow_state = "needs_captioning"
        elif s["total_images"] > 0 and s["non_conforming_names"] > 0:
            workflow_state = "needs_renaming"
        elif s["total_images"] > 0 and s["without_captions"] == 0 and s["non_conforming_names"] == 0:
            workflow_state = "ready_to_train"
        elif len(seed_images) >= 2 and s["total_images"] == 0:
            workflow_state = "ready_to_generate"
        elif len(seed_images) > 0 and len(seed_images) < 2:
            workflow_state = "need_more_seeds"
        else:
            workflow_state = "empty"

        # Folder sizes for the directory tree display
        def folder_info(path: Path) -> dict:
            if not path.exists():
                return {"exists": False, "image_count": 0, "file_count": 0, "path": str(path)}
            images = [p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()]
            files  = [p for p in path.iterdir() if p.is_file()]
            return {"exists": True, "image_count": len(images), "file_count": len(files), "path": str(path)}

        return {
            "project_dir": str(project_dir),
            "project_name": project_dir.name,
            "config": {
                "trigger_word": config.character.trigger_word,
                "description": config.character.description,
                "gen_model": config.generation.model,
                "gen_count": config.generation.count,
                "caption_model": config.caption.model,
                "base_model": config.training.base_model,
                "rank": config.training.rank,
                "steps": config.training.steps,
                "backend": config.training.backend,
                "learning_rate": config.training.learning_rate,
            },
            "seed_images": seed_images,
            "dataset": dataset_stats,
            "output_files": output_files,
            "config_exists": (project_dir / PROJECT_FILENAME).exists(),
            "workflow_state": workflow_state,
            "folders": {
                "seed":    folder_info(dirs["seed"]),
                "dataset": folder_info(dirs["dataset"]),
                "output":  folder_info(dirs["output"]),
            },
        }

    def save_config(self, project_dir: str, config_data: dict) -> dict:
        """Save updated config values from the UI back to project.toml."""
        project_dir = Path(project_dir)
        config = load_project(project_dir)

        # Apply updates from UI
        if "trigger_word" in config_data:
            config.character.trigger_word = config_data["trigger_word"]
        if "description" in config_data:
            config.character.description = config_data["description"]
        if "gen_model" in config_data:
            config.generation.model = config_data["gen_model"]
        if "gen_count" in config_data:
            config.generation.count = int(config_data["gen_count"])
        if "base_model" in config_data:
            config.training.base_model = config_data["base_model"]
        if "rank" in config_data:
            config.training.rank = int(config_data["rank"])
        if "steps" in config_data:
            config.training.steps = int(config_data["steps"])
        if "backend" in config_data:
            config.training.backend = config_data["backend"]
        if "learning_rate" in config_data:
            config.training.learning_rate = float(config_data["learning_rate"])

        save_project(project_dir, config)
        return {"success": True}

    # -----------------------------------------------------------------------
    # Seed image management
    # -----------------------------------------------------------------------

    def copy_images_to_seed(self, project_dir: str, image_paths: list[str]) -> dict:
        """Copy selected images into the project's seed/ directory."""
        project_dir = Path(project_dir)
        seed_dir = project_dir / "seed"
        seed_dir.mkdir(parents=True, exist_ok=True)

        copied = []
        for src in image_paths:
            src = Path(src)
            dst = seed_dir / src.name
            # Avoid overwriting — add suffix if needed
            counter = 1
            while dst.exists():
                dst = seed_dir / f"{src.stem}_{counter}{src.suffix}"
                counter += 1
            shutil.copy2(str(src), str(dst))
            copied.append(str(dst))

        return {"copied": len(copied), "files": copied}

    def remove_seed_image(self, image_path: str) -> dict:
        """Remove an image from the seed directory."""
        path = Path(image_path)
        if path.exists() and path.parent.name == "seed":
            path.unlink()
            return {"success": True}
        return {"success": False, "error": "File not found or not in seed/"}

    # -----------------------------------------------------------------------
    # Tool runners — stream output back to the UI
    # -----------------------------------------------------------------------

    def _stream_subprocess(self, cmd: list[str], cwd: str):
        """Run a subprocess and stream its stdout to the UI log."""
        def _target():
            try:
                env = os.environ.copy()
                env["PYTHONIOENCODING"] = "utf-8"
                self._running_process = subprocess.Popen(
                    cmd,
                    cwd=cwd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
                for line in iter(self._running_process.stdout.readline, ""):
                    line = line.rstrip()
                    if line:
                        # Escape for JS string
                        safe = line.replace("\\", "\\\\").replace("`", "\\`").replace("$", "\\$")
                        self._window.evaluate_js(f'appendLog(`{safe}`)')

                self._running_process.wait()
                code = self._running_process.returncode
                self._running_process = None

                if code == 0:
                    self._window.evaluate_js('onToolComplete(true)')
                else:
                    self._window.evaluate_js(f'onToolComplete(false, {code})')

            except Exception as e:
                safe = str(e).replace("\\", "\\\\").replace("`", "\\`")
                self._window.evaluate_js(f'appendLog(`ERROR: {safe}`)')
                self._window.evaluate_js('onToolComplete(false, -1)')

        thread = threading.Thread(target=_target, daemon=True)
        thread.start()
        return {"started": True}

    def run_generator(self, project_dir: str, options: dict) -> dict:
        """Start the dataset generator tool."""
        cmd = [
            sys.executable, "-m", "tools.generate_dataset",
            "--project-dir", project_dir,
        ]
        if options.get("count"):
            cmd += ["--count", str(options["count"])]
        if options.get("mode"):
            cmd += ["--mode", options["mode"]]
        if options.get("seed"):
            cmd += ["--seed", str(options["seed"])]

        return self._stream_subprocess(cmd, str(ROOT))

    def run_captioner(self, project_dir: str, options: dict) -> dict:
        """Start the dataset captioner tool."""
        cmd = [
            sys.executable, "-m", "tools.caption_dataset",
            "--project-dir", project_dir,
        ]
        if options.get("rename_only"):
            cmd.append("--rename-only")
        if options.get("caption_only"):
            cmd.append("--caption-only")
        if options.get("dry_run"):
            cmd.append("--dry-run")

        return self._stream_subprocess(cmd, str(ROOT))

    def run_trainer(self, project_dir: str, options: dict) -> dict:
        """Start the LoRA trainer tool."""
        cmd = [
            sys.executable, "-m", "tools.train_lora",
            "--project-dir", project_dir,
        ]
        if options.get("backend"):
            cmd += ["--backend", options["backend"]]
        if options.get("config_only"):
            cmd.append("--config-only")
        if options.get("steps"):
            cmd += ["--steps", str(options["steps"])]
        if options.get("rank"):
            cmd += ["--rank", str(options["rank"])]
        if options.get("lr"):
            cmd += ["--lr", str(options["lr"])]

        return self._stream_subprocess(cmd, str(ROOT))

    def stop_tool(self) -> dict:
        """Kill the currently running tool process."""
        if self._running_process:
            self._running_process.terminate()
            self._running_process = None
            return {"stopped": True}
        return {"stopped": False}

    def get_defaults(self) -> dict:
        """Return default config values for fresh projects."""
        return {
            "gen_model": DEFAULT_GEN_MODEL,
            "gen_count": DEFAULT_GEN_COUNT,
            "base_model": DEFAULT_BASE_MODEL,
            "rank": DEFAULT_RANK,
            "steps": DEFAULT_STEPS,
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    api = ToolboxAPI()

    window = webview.create_window(
        title="LoRA Toolbox",
        url=str(HTML_PATH),
        js_api=api,
        width=1100,
        height=780,
        min_size=(900, 640),
        background_color="#0d0d12",
        frameless=False,
    )

    api._window = window

    webview.start(debug=False)


if __name__ == "__main__":
    main()
