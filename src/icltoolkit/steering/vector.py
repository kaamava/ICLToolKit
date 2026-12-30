"""Portable activation vectors and paired direction estimation."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..core.exceptions import DataLeakageError
from ..core.fingerprint import fingerprint
from ..core.isolation import resource_keys


def resource_digests(items):
    keys = set()
    for item in items:
        keys.update(resource_keys(item))
        if not item.has_images and item.text.strip():
            keys.add(f"text:{item.text.strip()}")
        if "source_local_id" in item.metadata:
            keys.add(f"item:{item.metadata['source_local_id']}")
    return tuple(sorted(fingerprint(key, length=40) for key in keys))


def paired_direction(differences, *, reduction="pca"):
    """Estimate one direction jointly across layers, starting from target minus source."""
    deltas = np.asarray(differences, dtype=np.float64)
    if deltas.ndim != 3 or not all(deltas.shape) or not np.isfinite(deltas).all():
        raise ValueError("Expected finite differences with shape [pairs, layers, hidden].")
    flat = deltas.reshape(len(deltas), -1)
    mean = flat.mean(axis=0)
    if reduction == "mean":
        result = mean
    elif reduction == "pca":
        # The paired objective maximizes E[(d @ v)^2] without centering.
        result = np.linalg.svd(flat, full_matrices=False)[2][0]
        alignment = float(result @ mean)
        if abs(alignment) <= 1e-12 * np.linalg.norm(flat):
            alignment = result[np.argmax(np.abs(result))]
        if alignment < 0:
            result = -result
    else:
        raise ValueError("reduction must be 'pca' or 'mean'.")
    if not np.any(flat) or not np.any(result):
        raise ValueError("The paired examples give a zero steering direction.")
    return result.reshape(deltas.shape[1:]).astype(np.float32)


@dataclass(frozen=True, eq=False)
class SteeringVector:
    """One row per decoder layer. No prompts, answers or model weights are serialized."""

    method: str
    model_id: str
    layer_path: str
    layers: tuple[int, ...]
    site: str
    values: np.ndarray
    count: int
    resources: tuple[str, ...] = ()

    def __post_init__(self):
        layers = tuple(self.layers)
        if self.method not in ("icv", "task_vector", "mean_difference"):
            raise ValueError("Unknown vector method.")
        if (
            not layers
            or any(type(i) is not int or i < 0 for i in layers)
            or len(set(layers)) != len(layers)
        ):
            raise ValueError("Expected distinct, nonnegative decoder layer indices.")
        if self.site not in ("block", "mlp") or (
            self.method == "task_vector" and (self.site != "block" or len(layers) != 1)
        ):
            raise ValueError("Task vectors patch one block. Directions use block or mlp.")
        if type(self.count) is not int or self.count < 1:
            raise ValueError("Expected a positive number of extraction inputs.")
        if not all(isinstance(s, str) and s.strip() for s in (self.model_id, self.layer_path)):
            raise ValueError("A model ID and layer path are required.")
        a = np.ascontiguousarray(self.values, dtype="<f4")
        if a.ndim != 2 or len(a) != len(layers) or not a.size or not np.isfinite(a).all():
            raise ValueError("Expected finite values with shape [layers, hidden].")
        if not np.any(a):
            raise ValueError("Empty steering signal.")
        object.__setattr__(self, "values", np.frombuffer(a.tobytes(), dtype="<f4").reshape(a.shape))
        object.__setattr__(self, "layers", layers)
        object.__setattr__(self, "resources", tuple(self.resources))

    def metadata(self):
        return {
            name: getattr(self, name)
            for name in ("method", "model_id", "layer_path", "layers", "site", "count", "resources")
        }

    @property
    def fingerprint(self):
        content = hashlib.sha256(self.values.tobytes()).hexdigest()
        return fingerprint([self.metadata(), content], prefix="steer_", length=40)

    def bind(self, items):
        return replace(
            self, resources=tuple(sorted(set(self.resources).union(resource_digests(items))))
        )

    def check_queries(self, queries):
        if self.resources and set(self.resources).intersection(resource_digests(queries)):
            raise DataLeakageError("A query shares a resource with the vector extraction set.")

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps(dict(self.metadata(), version=1, fingerprint=self.fingerprint))
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            with tmp.open("wb") as f:
                np.savez_compressed(f, metadata=meta, values=self.values)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return path

    @classmethod
    def load(cls, path: str | Path) -> SteeringVector:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"].item()))
            if meta.pop("version", None) != 1:
                raise ValueError("Unsupported steering vector format.")
            expected = meta.pop("fingerprint", None)
            vector = cls(values=data["values"], **meta)
        if vector.fingerprint != expected:
            raise ValueError("Steering vector fingerprint mismatch.")
        return vector
