"""Summarize attention probabilities with processor-aligned token spans."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def attention_by_span(
    attention: np.ndarray,
    spans: Mapping[str, tuple[int, int]],
    *,
    query_rows: Sequence[int] = (-1,),
) -> dict[str, np.ndarray]:
    """Return mean attention mass per span, keeping leading layer/head axes.

    Last two axes are query and key tokens. Spans are disjoint half-open
    key ranges after image expansion. Unassigned keys are reported as "other".
    """
    weights = np.asarray(attention)
    if weights.ndim < 2 or not weights.size or not spans or "other" in spans:
        raise ValueError("Provide nonempty attention and spans. 'other' is reserved.")
    indices = np.asarray(query_rows)
    if (
        indices.ndim != 1
        or not indices.size
        or indices.dtype.kind not in "iu"
        or np.any(indices < -weights.shape[-2])
        or np.any(indices >= weights.shape[-2])
    ):
        raise ValueError("Invalid query row indices.")
    indices = indices.astype(np.intp) % weights.shape[-2]
    if len(set(indices)) != len(indices):
        raise ValueError("Repeated query row.")
    selected = np.take(weights, indices, axis=-2).astype(np.float64)
    if (
        not np.all(np.isfinite(selected))
        or np.any(selected < 0)
        or not np.allclose(selected.sum(axis=-1), 1, atol=0.005)
    ):
        raise ValueError("Expected non-negative attention probabilities with unit row sums.")
    mass = selected.mean(axis=-2)
    occupied = np.zeros(mass.shape[-1], dtype=bool)
    result = {}
    for name, (start, stop) in spans.items():
        if (
            not isinstance(start, (int, np.integer))
            or not isinstance(stop, (int, np.integer))
            or not 0 <= start < stop <= occupied.size
            or occupied[start:stop].any()
        ):
            raise ValueError(f"Invalid or overlapping token span {name!r}.")
        occupied[start:stop] = True
        result[name] = mass[..., start:stop].sum(axis=-1)
    result["other"] = mass[..., ~occupied].sum(axis=-1)
    return result
