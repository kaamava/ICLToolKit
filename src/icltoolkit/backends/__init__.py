"""Offline, local decoder and OpenAI-compatible inference backends."""

from __future__ import annotations

from typing import Any

from ..core.exceptions import ConfigError
from ..core.protocols import ModelBackend
from ..core.registry import default_registry
from .mock import MockBackend
from .openai_compat import OpenAICompatBackend, rendered_to_openai_messages


def build_backend_from_config(cfg: dict[str, Any] | ModelBackend | None) -> ModelBackend:
    if cfg is None:
        return MockBackend()
    if not isinstance(cfg, dict):
        return cfg
    c = dict(cfg)
    btype = str(c.pop("type", c.pop("backend", "mock")))
    if btype in ("mock", "mock_first_demo"):
        if btype == "mock_first_demo":
            c.setdefault("strategy", "copy_first_demo")
        return MockBackend(**c)
    if btype in ("openai_compat", "openai"):
        return OpenAICompatBackend(**c)
    if btype == "hf_steering":
        from ..steering import SteeringBackend

        return SteeringBackend.from_pretrained(**c)
    if default_registry.has("backend", btype):
        return default_registry.create("backend", btype, **c)
    raise ConfigError(f"Unknown backend type: {btype!r}")


__all__ = [
    "MockBackend",
    "OpenAICompatBackend",
    "build_backend_from_config",
    "rendered_to_openai_messages",
]
