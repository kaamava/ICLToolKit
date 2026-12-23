from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence

from ..core.types import SelectionCandidate


def apply_presentation_order(
    selected_ids: Sequence[str],
    *,
    strategy: str = "as_selected",
    scores: dict[str, float] | None = None,
    seed: int | None = None,
    query_id: str = "",
) -> tuple[str, ...]:
    """Reorder selected demos using a per-query seed for random order."""
    items = list(selected_ids)
    if len(items) <= 1 or strategy in ("as_selected", "default", ""):
        return tuple(items)
    if strategy == "reverse":
        return tuple(reversed(items))
    if strategy == "similarity_desc":
        score_map = scores or {}
        indexed = list(enumerate(items))
        indexed.sort(key=lambda pair: (-float(score_map.get(pair[1], 0.0)), pair[0]))
        return tuple(item for _, item in indexed)
    if strategy == "similarity_asc":
        score_map = scores or {}
        indexed = list(enumerate(items))
        indexed.sort(key=lambda pair: (float(score_map.get(pair[1], 0.0)), -pair[0]))
        return tuple(item for _, item in indexed)
    if strategy == "random":
        base = 0 if seed is None else int(seed)
        h = int(hashlib.sha256(f"order:{base}:{query_id}".encode("utf-8")).hexdigest()[:16], 16)
        rng = random.Random(h)
        rng.shuffle(items)
        return tuple(items)
    raise ValueError(
        f"Unsupported presentation_order {strategy!r}. "
        "Valid options: as_selected, reverse, similarity_desc, similarity_asc, random."
    )


def score_map_from_candidates(candidates: Sequence[SelectionCandidate]) -> dict[str, float]:
    return {c.demo_id: c.score for c in candidates}
