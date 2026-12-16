"""Where Stenographist keeps its files: the same per-user folders whether it runs from a source checkout or an
installed package (whose own folder is read-only).

  ~/.config/stenographist/config.json       settings
  ~/.local/share/stenographist/clips/       recordings saved for tuning
  ~/.local/share/stenographist/models/      speech models (a checkout's own models/ folder wins if it has one)
  ~/.local/share/stenographist/venv/        Python libraries, set up on first start (a checkout's .venv wins)
  ~/.local/share/stenographist/gpu-runtime/ Intel GPU driver, set up on first start (a checkout's copy wins)
  ~/.cache/stenographist/ov/                compiled model cache (a checkout's .ov_cache/ wins if it has one)

Standard library only: firstrun.py imports this with the system Python, before any of the libraries exist.
"""
from __future__ import annotations

import fcntl
import os
from pathlib import Path

APP = "stenographist"
LEGACY = "whisper-live"  # the app's old name: its settings and clips are moved over once
ROOT = Path(__file__).resolve().parent


def _xdg(var: str, default: str) -> Path:
    return Path(os.environ.get(var) or Path.home() / default)


CONFIG_HOME = _xdg("XDG_CONFIG_HOME", ".config")
DATA_HOME = _xdg("XDG_DATA_HOME", ".local/share")
RUNTIME_DIR = Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp")

CONFIG = CONFIG_HOME / APP / "config.json"
DATA_DIR = DATA_HOME / APP
CLIPS = DATA_DIR / "clips"
VENV = DATA_DIR / "venv"
GPU_RUNTIME = DATA_DIR / "gpu-runtime"
LOCK = RUNTIME_DIR / f"{APP}.lock"
LEGACY_LOCK = RUNTIME_DIR / f"{LEGACY}.lock"


def _checkout_or(local: Path, per_user: Path) -> Path:
    return local if local.is_dir() else per_user


MODELS_DIR = _checkout_or(ROOT / "models", DATA_DIR / "models")
CACHE_DIR = _checkout_or(ROOT / ".ov_cache", _xdg("XDG_CACHE_HOME", ".cache") / APP / "ov")


def model_dir(name: str) -> Path:
    """'small-int8' -> <models>/whisper-small-int8-ov"""
    return MODELS_DIR / f"whisper-{name}-ov"


def have_model(name: str) -> bool:
    return (model_dir(name) / "openvino_encoder_model.xml").exists()


def legacy_running() -> bool:
    """True while the app still runs under its old name (it holds whisper-live.lock)."""
    try:
        with open(LEGACY_LOCK) as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(f, fcntl.LOCK_UN)
    except OSError:
        pass
    return False


def migrate(log=print) -> None:
    """Move settings and clips from the old name's folders, once. Entries already in the new folder win.
    Call only while the old app isn't running (legacy_running() is False)."""
    for old, new in ((CONFIG_HOME / LEGACY, CONFIG_HOME / APP), (DATA_HOME / LEGACY, DATA_DIR)):
        if not old.is_dir() or old.is_symlink():
            continue
        try:
            if not new.exists():
                new.parent.mkdir(parents=True, exist_ok=True)
                os.rename(old, new)
                log(f"moved {old} -> {new}")
                continue
            for item in sorted(old.iterdir()):  # both exist: bring over what the new folder lacks
                if not (new / item.name).exists():
                    os.rename(item, new / item.name)
                    log(f"moved {item} -> {new / item.name}")
            if not any(old.iterdir()):
                old.rmdir()
        except OSError as e:
            log(f"! could not move {old} -> {new}: {e}")
