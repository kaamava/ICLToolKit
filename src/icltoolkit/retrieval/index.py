from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class ExactNumpyIndex:
    """Exact inner-product search with deterministic tie breaking."""

    def __init__(self, ids: Sequence[str], vectors: np.ndarray, *, normalize: bool = True) -> None:
        self.ids = [str(x) for x in ids]
        self.normalize = normalize
        if len(self.ids) == 0:
            self.vectors = np.zeros((0, 0), dtype=np.float32)
        else:
            self.vectors = _normalize_rows(vectors) if normalize else np.asarray(vectors, dtype=np.float32)

    def search(self, query_vec: np.ndarray, *, top_k: int | None = None) -> list[tuple[str, float]]:
        if len(self.ids) == 0:
            return []
        q = _normalize_rows(query_vec)[0] if self.normalize else np.asarray(query_vec, dtype=np.float32).reshape(-1)
        scores = self.vectors @ q
        pairs = [(self.ids[i], float(scores[i])) for i in range(len(self.ids))]
        pairs.sort(key=lambda item: (-item[1], item[0]))
        if top_k is not None:
            return pairs[: max(0, int(top_k))]
        return pairs


class FaissIndex:
    """Load FAISS on demand for inner-product search."""

    def __init__(self, ids: Sequence[str], vectors: np.ndarray, *, normalize: bool = True) -> None:
        try:
            import faiss  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "faiss is required for FaissIndex. Install with `pip install 'icltoolkit[faiss]'`."
            ) from exc
        self.ids = [str(x) for x in ids]
        self.normalize = normalize
        self._faiss = faiss
        if len(self.ids) == 0:
            self._index = None
            return
        mat = _normalize_rows(vectors) if normalize else np.asarray(vectors, dtype=np.float32)
        mat = np.ascontiguousarray(mat, dtype=np.float32)
        self._index = faiss.IndexFlatIP(mat.shape[1])
        self._index.add(mat)

    def search(self, query_vec: np.ndarray, *, top_k: int | None = None) -> list[tuple[str, float]]:
        if self._index is None or len(self.ids) == 0:
            return []
        k = len(self.ids) if top_k is None else min(len(self.ids), max(0, int(top_k)))
        if k == 0:
            return []
        q = _normalize_rows(query_vec) if self.normalize else np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        q = np.ascontiguousarray(q, dtype=np.float32)
        scores, indices = self._index.search(q, k)
        pairs: list[tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if int(idx) >= 0:
                pairs.append((self.ids[int(idx)], float(score)))
        pairs.sort(key=lambda item: (-item[1], item[0]))
        return pairs


def build_vector_index(
    ids: Sequence[str],
    vectors: np.ndarray,
    *,
    index_type: str = "exact",
    normalize: bool = True,
) -> ExactNumpyIndex | FaissIndex:
    if index_type == "exact":
        return ExactNumpyIndex(ids, vectors, normalize=normalize)
    if index_type == "faiss":
        return FaissIndex(ids, vectors, normalize=normalize)
    raise ValueError(f"Unsupported index_type: {index_type!r}. Use 'exact' or 'faiss'.")
