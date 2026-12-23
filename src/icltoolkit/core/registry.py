from __future__ import annotations

from collections.abc import Callable
from typing import Any

Factory = Callable[..., Any]


class ComponentRegistry:
    """Resolve component factories by category and name."""

    def __init__(self) -> None:
        self._buckets: dict[str, dict[str, Factory]] = {
            "source": {},
            "text_encoder": {},
            "image_encoder": {},
            "selector": {},
            "backend": {},
            "scorer": {},
            "exporter": {},
        }

    def register(self, kind: str, name: str, factory: Factory | None = None) -> Any:
        if kind not in self._buckets:
            raise KeyError(f"Unknown component kind: {kind!r}. Valid: {sorted(self._buckets)}")

        def _decorator(fn: Factory) -> Factory:
            self._buckets[kind][name] = fn
            return fn

        if factory is not None:
            return _decorator(factory)
        return _decorator

    def get(self, kind: str, name: str) -> Factory:
        if kind not in self._buckets:
            raise KeyError(f"Unknown component kind: {kind!r}")
        if name not in self._buckets[kind]:
            available = sorted(self._buckets[kind])
            raise KeyError(f"{kind} {name!r} is not registered. Available: {available}")
        return self._buckets[kind][name]

    def create(self, kind: str, name: str, **kwargs: Any) -> Any:
        factory = self.get(kind, name)
        return factory(**kwargs)

    def list(self, kind: str) -> list[str]:
        if kind not in self._buckets:
            raise KeyError(f"Unknown component kind: {kind!r}")
        return sorted(self._buckets[kind])

    def has(self, kind: str, name: str) -> bool:
        return kind in self._buckets and name in self._buckets[kind]


default_registry = ComponentRegistry()
