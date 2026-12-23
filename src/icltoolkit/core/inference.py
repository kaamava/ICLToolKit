"""Keep replayable prompts independent of model settings."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from .fingerprint import fingerprint
from .types import Episode, RenderedRequest


def backend_fingerprint(backend: Any, *, native_model: str | None = None) -> str:
    """Use declared model settings to decide whether predictions can be reused."""
    hook = getattr(backend, "cache_identity", None)
    if callable(hook):
        settings = hook()
    elif native_model is not None:
        fields = (
            "model_name",
            "model_path",
            "revision",
            "version",
            "temperature",
            "max_tokens",
            "max_new_tokens",
            "top_p",
            "top_k",
            "do_sample",
            "seed",
            "api_base",
            "base_url",
            "kwargs",
            "generation_kwargs",
            "gen_kwargs",
            "model_version",
            "generation_config",
        )
        settings = {k: getattr(backend, k) for k in fields if hasattr(backend, k)}
        try:
            fingerprint(settings)
        except TypeError:
            # Skip reuse when the model settings cannot be serialized.
            settings = {"uncacheable": uuid4().hex}
    else:
        settings = {"uncacheable": uuid4().hex}
    return fingerprint(
        {
            "type": f"{type(backend).__module__}.{type(backend).__qualname__}",
            "name": getattr(backend, "name", None),
            "model": native_model or getattr(backend, "model_name", None),
            "settings": settings,
        },
        prefix="backend_",
        length=40,
    )


def inference_fingerprint(backend_key: str, ep: Episode, rendered: RenderedRequest) -> str:
    return fingerprint(
        {
            "backend": backend_key,
            "episode_id": ep.episode_id,
            "query_id": ep.query.id,
            "episode": ep.episode_fingerprint,
            "request": rendered.request_fingerprint,
            "seed": ep.seed,
            "binding": ep.binding_key,
        },
        prefix="infer_",
        length=40,
    )
