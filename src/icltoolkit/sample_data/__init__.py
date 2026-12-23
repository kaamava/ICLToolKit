"""Offline text and image examples."""

from __future__ import annotations

from pathlib import Path


def get_sample_root() -> Path:
    return Path(__file__).resolve().parent


def get_sample_path(relative_path: str) -> Path:
    target = (get_sample_root() / relative_path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Bundled sample file not found: {relative_path!r} ({target})")
    return target
