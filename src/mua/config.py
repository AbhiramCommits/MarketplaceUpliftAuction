"""Configuration loading helpers. Paths are resolved relative to the repo root."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    return _REPO_ROOT


def shown(path: str | Path) -> str:
    """The path as reports show it: relative to the repo root when it is inside."""
    p = Path(path)
    return str(p.relative_to(_REPO_ROOT)) if p.is_relative_to(_REPO_ROOT) else str(p)


def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    with p.open() as fh:
        return yaml.safe_load(fh) or {}


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else _REPO_ROOT / p
