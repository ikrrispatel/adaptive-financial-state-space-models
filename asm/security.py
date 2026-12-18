"""Security boundaries for configs and serialized research artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json_object(path: Path, max_bytes: int = 2_000_000) -> dict[str, Any]:
    """Load a bounded JSON object; never executes Python or pickle payloads."""

    if max_bytes <= 0 or not path.is_file():
        raise ValueError("artifact path is missing or max_bytes is invalid")
    if path.stat().st_size > max_bytes:
        raise ValueError("JSON artifact exceeds configured size limit")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid JSON artifact") from exc
    if not isinstance(value, dict):
        raise ValueError("JSON artifact must contain an object")
    return value


def validate_config(config: dict[str, Any], allowed_keys: set[str]) -> dict[str, Any]:
    if not isinstance(config, dict) or not set(config).issubset(allowed_keys):
        raise ValueError("configuration contains unknown keys")
    return config


def contained_path(base: Path, candidate: Path) -> Path:
    base = base.resolve()
    path = candidate.resolve()
    try:
        path.relative_to(base)
    except ValueError as exc:
        raise ValueError("artifact path escapes configured base directory") from exc
    return path


def load_torch_state_dict(path: Path, max_bytes: int = 500_000_000) -> dict[str, Any]:
    """Load tensor weights only; arbitrary pickle objects are rejected by PyTorch."""

    if max_bytes <= 0 or not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError("model artifact is missing or exceeds the size limit")
    try:
        import torch

        state = torch.load(path, map_location="cpu", weights_only=True)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise ValueError("unable to load safe tensor-only artifact") from exc
    if not isinstance(state, dict):
        raise ValueError("model artifact must be a state dictionary")
    return state
