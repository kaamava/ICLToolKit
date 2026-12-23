from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from ..core.io import ensure_dir, read_json, write_json

Modality = Literal["text", "image"]


class EmbeddingCache:
    """Cache embeddings by modality, encoder fingerprint, and item key."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._store: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        self._stats: dict[str, dict[str, int]] = {
            "text": {"hits": 0, "misses": 0, "compute_calls": 0},
            "image": {"hits": 0, "misses": 0, "compute_calls": 0},
        }

    def stats(self) -> dict[str, dict[str, int]]:
        return {k: dict(v) for k, v in self._stats.items()}

    def _bucket_path(self, modality: Modality, encoder_fp: str) -> tuple[Path, Path] | None:
        if self.cache_dir is None:
            return None
        folder = ensure_dir(self.cache_dir / modality)
        return folder / f"{encoder_fp}.npz", folder / f"{encoder_fp}.keys.json"

    def _load_bucket(self, modality: Modality, encoder_fp: str) -> dict[str, np.ndarray]:
        bucket_key = (modality, encoder_fp)
        if bucket_key in self._store:
            return self._store[bucket_key]
        bucket: dict[str, np.ndarray] = {}
        paths = self._bucket_path(modality, encoder_fp)
        if paths is not None:
            npz_path, keys_path = paths
            if npz_path.exists() and keys_path.exists():
                keys: list[str] = read_json(keys_path)
                with np.load(npz_path) as data:
                    arr = data["embeddings"]
                for k, vec in zip(keys, arr):
                    bucket[k] = np.asarray(vec, dtype=np.float32)
        self._store[bucket_key] = bucket
        return bucket

    def _save_bucket(self, modality: Modality, encoder_fp: str, bucket: dict[str, np.ndarray]) -> None:
        paths = self._bucket_path(modality, encoder_fp)
        if paths is None or not bucket:
            return
        npz_path, keys_path = paths
        keys = sorted(bucket.keys())
        mat = np.stack([bucket[k] for k in keys], axis=0).astype(np.float32)
        np.savez_compressed(npz_path, embeddings=mat)
        write_json(keys_path, keys)

    def get_or_compute(
        self,
        *,
        modality: Modality,
        encoder_fingerprint: str,
        keys: Sequence[str],
        values: Sequence[str],
        compute_fn: Callable[[Sequence[str]], np.ndarray],
    ) -> np.ndarray:
        if len(keys) != len(values):
            raise ValueError("keys and values must have identical lengths.")
        if not keys:
            return np.zeros((0, 0), dtype=np.float32)

        bucket = self._load_bucket(modality, encoder_fingerprint)
        missing_keys: list[str] = []
        missing_values: list[str] = []
        seen_missing: set[str] = set()

        for k, v in zip(keys, values):
            if k in bucket:
                self._stats[modality]["hits"] += 1
            else:
                self._stats[modality]["misses"] += 1
                if k not in seen_missing:
                    seen_missing.add(k)
                    missing_keys.append(k)
                    missing_values.append(v)

        if missing_values:
            self._stats[modality]["compute_calls"] += 1
            computed = np.asarray(compute_fn(missing_values), dtype=np.float32)
            if computed.ndim == 1:
                computed = computed.reshape(1, -1)
            if computed.shape[0] != len(missing_keys):
                raise ValueError(
                    f"Encoder returned {computed.shape[0]} vectors for {len(missing_keys)} inputs."
                )
            for k, vec in zip(missing_keys, computed):
                bucket[k] = np.asarray(vec, dtype=np.float32)
            self._save_bucket(modality, encoder_fingerprint, bucket)

        return np.stack([bucket[k] for k in keys], axis=0).astype(np.float32)
