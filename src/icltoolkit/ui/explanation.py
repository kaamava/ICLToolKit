"""Build a self-contained, offline view of a paired explanation."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path
from typing import Any

from ..core.io import atomic_write_text
from ..core.types import DemoRecord, EpisodePlan, Query


def _thumbnail(path: str) -> str | None:
    from PIL import Image, ImageOps

    if path.startswith(("data:", "http:", "https:")):
        return None
    try:
        with Image.open(path) as image:
            image.thumbnail((180, 140))
            buffer = BytesIO()
            ImageOps.exif_transpose(image).convert("RGB").save(buffer, "JPEG", quality=85, exif=b"")
            return base64.b64encode(buffer.getvalue()).decode("ascii")
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def write_explanation_html(
    path: Path, report: dict[str, Any], plan: EpisodePlan, *, thumbnails: bool = False
) -> Path:
    media: dict[str, int] = {}
    images: list[str | None] = []

    def describe(item: Query | DemoRecord) -> dict[str, Any]:
        slots = []
        for src in item.image_paths:
            if src not in media:
                media[src] = len(images)
                images.append(_thumbnail(src) if thumbnails else None)
            slots.append(media[src])
        return {"id": item.id, "text": item.text, "images": slots}

    episodes = [
        {
            "query": describe(ep.query),
            "demos": [{**describe(d), "answer": d.answer} for d in ep.demos],
            "seed": ep.seed,
            "format": ep.prompt_config.format,
        }
        for ep in plan.episodes
    ]
    template = Path(__file__).with_name("static") / "explanation.html"
    payload = json.dumps(
        {**report, "episodes": episodes, "images": images}, ensure_ascii=False, allow_nan=False
    ).replace("<", "\\u003c")
    return atomic_write_text(
        path, template.read_text(encoding="utf-8").replace("__REPORT_DATA__", payload)
    )
