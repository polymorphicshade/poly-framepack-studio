"""The Generate page's last submitted state, kept on disk so the "Restore" button (and
GET /api/last-state) can bring it back after a page reload or a restart.

Each "Add to Queue" click saves every Generate control by name: the generation type, prompts,
sliders, LoRAs and sequence keyframe settings in ``state.json``, and the input images and video
as files next to it. Named values (rather than the controls' order) mean a state saved by a
version with different controls still restores whatever controls both versions have.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from modules import paths

DEFAULT_DIR = paths.SETTINGS_DIR / "last_state"
STATE_FILE = "state.json"


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _store_media(directory: Path, name: str, value) -> str | None:
    """Write one image (numpy array) or video (file path) and return its file name."""
    if value is None:
        return None
    tag = uuid.uuid4().hex[:8]
    if isinstance(value, np.ndarray):
        file_name = f"{name}_{tag}.png"
        Image.fromarray(np.ascontiguousarray(value).astype(np.uint8)).save(directory / file_name)
        return file_name
    if isinstance(value, dict):  # Gradio file payloads
        value = value.get("path") or value.get("video", {}).get("path")
    if isinstance(value, (str, os.PathLike)) and os.path.isfile(value):
        file_name = f"{name}_{tag}{Path(value).suffix.lower() or '.mp4'}"
        shutil.copyfile(value, directory / file_name)
        return file_name
    return None


def save(values: dict, media: dict, directory: str | os.PathLike | None = None) -> dict:
    """Store the controls' values (name: JSON-able value) and media (name: numpy image, video
    path or None). Replaces the previous state; returns what was written to state.json."""
    directory = Path(directory or DEFAULT_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    previous = load(directory)
    state = {
        "saved": time.time(),
        "values": _jsonable(values),
        "media": {name: _store_media(directory, name, value) for name, value in media.items()},
    }
    tmp = directory / f"{STATE_FILE}.tmp"
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, directory / STATE_FILE)

    # Drop the previous state's files (new ones have fresh names, so nothing in use is touched)
    keep = {f for f in state["media"].values() if f}
    for old in (previous or {}).get("media", {}).values():
        if old and old not in keep:
            try:
                (directory / old).unlink()
            except OSError:
                pass
    return state


def load(directory: str | os.PathLike | None = None) -> dict | None:
    """The saved state, or None if there is none. Media entries whose files are gone become None."""
    directory = Path(directory or DEFAULT_DIR)
    try:
        state = json.loads((directory / STATE_FILE).read_text(encoding="utf-8"))
        if not isinstance(state.get("values"), dict) or not isinstance(state.get("media"), dict):
            return None
    except (OSError, ValueError, AttributeError):
        return None
    state["media"] = {name: f if isinstance(f, str) and (directory / f).is_file() else None
                      for name, f in state["media"].items()}
    return state


def media_path(state: dict, name: str, directory: str | os.PathLike | None = None) -> str | None:
    file_name = state["media"].get(name)
    return str(Path(directory or DEFAULT_DIR) / file_name) if file_name else None


def load_image(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))
