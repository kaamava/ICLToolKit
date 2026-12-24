from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..core.exceptions import SelectionError
from ..core.fingerprint import fingerprint
from ..core.isolation import ResourceIndex
from ..core.protocols import BankView, ImageEncoder, Selector, TextEncoder
from ..core.registry import default_registry
from ..core.types import DemoRecord, Query, SelectionCandidate, SelectionResult
from ..encoders.cache import EmbeddingCache
from ..encoders.text import HashTextEncoder, TfidfTextEncoder
from ..prompts.ordering import apply_presentation_order, score_map_from_candidates
from .index import build_vector_index


def apply_shared_filters(
    query: Query,
    bank_view: BankView,
    *,
    exclude_query_id: bool = True,
    exclude_query_group: bool = True,
    exclude_ids: Sequence[str] = (),
    sources: Sequence[str] | None = None,
    splits: Sequence[str] | None = None,
    subsets: Sequence[str] | None = None,
) -> BankView:
    """Apply the same eligibility rules to manual and automatic selection."""
    ex_ids = list(exclude_ids)
    if exclude_query_id:
        ex_ids.append(query.id)
    ex_groups = [query.effective_group_id] if exclude_query_group else []
    if exclude_query_group:
        resources = getattr(bank_view, "resources", None)
        if not isinstance(resources, ResourceIndex):
            resources = ResourceIndex(bank_view.all())
        ex_ids.extend(resources.excluded_ids([query], include_id=exclude_query_id))
    return bank_view.filter(
        exclude_ids=ex_ids,
        exclude_group_ids=ex_groups,
        sources=sources,
        splits=splits,
        subsets=subsets,
    )


def _query_seed(seed: int | None, query_id: str, salt: str = "") -> int:
    base = 0 if seed is None else int(seed)
    digest = hashlib.sha256(f"{base}:{salt}:{query_id}".encode("utf-8")).hexdigest()[:16]
    return int(digest, 16)


def _text_cache_key(item_id: str, text: str) -> str:
    return fingerprint({"id": item_id, "text": text}, length=20)


def _image_cache_key(record: DemoRecord | Query) -> str:
    img_parts = [p for p in record.parts if p.type == "image"]
    if not img_parts:
        raise SelectionError(f"Record {record.id!r} does not contain an image for visual retrieval.")
    return img_parts[0].media_identity()


def _primary_image_path(record: DemoRecord | Query) -> str:
    paths = record.image_paths
    if not paths:
        raise SelectionError(f"Record {record.id!r} does not contain an image for visual retrieval.")
    return paths[0]


def _encode_text_records(
    encoder: TextEncoder,
    cache: EmbeddingCache,
    records: Sequence[DemoRecord],
    query: Query,
) -> tuple[np.ndarray, np.ndarray]:
    bank_keys = [_text_cache_key(r.id, r.text) for r in records]
    bank_texts = [r.text for r in records]
    if isinstance(encoder, TfidfTextEncoder):
        encoder.fit(bank_texts, cache_dir=cache.cache_dir)
    bank_vecs = cache.get_or_compute(
        modality="text",
        encoder_fingerprint=encoder.fingerprint,
        keys=bank_keys,
        values=bank_texts,
        compute_fn=encoder.encode_texts,
    )
    q_key = _text_cache_key(f"query:{query.id}", query.text)
    q_vec = cache.get_or_compute(
        modality="text",
        encoder_fingerprint=encoder.fingerprint,
        keys=[q_key],
        values=[query.text],
        compute_fn=encoder.encode_texts,
    )[0]
    return bank_vecs, q_vec


def _encode_image_records(
    encoder: ImageEncoder,
    cache: EmbeddingCache,
    records: Sequence[DemoRecord],
    query: Query,
) -> tuple[np.ndarray, np.ndarray]:
    bank_keys = [_image_cache_key(r) for r in records]
    bank_paths = [_primary_image_path(r) for r in records]
    bank_vecs = cache.get_or_compute(
        modality="image",
        encoder_fingerprint=encoder.fingerprint,
        keys=bank_keys,
        values=bank_paths,
        compute_fn=encoder.encode_images,
    )
    q_key = _image_cache_key(query)
    q_path = _primary_image_path(query)
    q_vec = cache.get_or_compute(
        modality="image",
        encoder_fingerprint=encoder.fingerprint,
        keys=[q_key],
        values=[q_path],
        compute_fn=encoder.encode_images,
    )[0]
    return bank_vecs, q_vec


def _lazy_default_image_encoder() -> ImageEncoder:
    from ..encoders.image import CLIPImageEncoder

    return CLIPImageEncoder()


def run_selector(
    selector: Selector,
    query: Query,
    bank_view: BankView,
    *,
    k: int,
    seed: int | None = None,
    presentation_order: str = "as_selected",
    exclude_query_id: bool = True,
    exclude_query_group: bool = True,
    exclude_ids: Sequence[str] = (),
    sources: Sequence[str] | None = None,
    splits: Sequence[str] | None = None,
    subsets: Sequence[str] | None = None,
) -> SelectionResult:
    """Filter candidates, validate the selection, and order it for presentation."""
    if k < 0:
        raise SelectionError(f"k must be >= 0, got {k}")
    selector_name = getattr(selector, "name", selector.__class__.__name__)
    if k == 0:
        if isinstance(selector, QuotaCompositeSelector):
            selector.validate_k(k)
        return SelectionResult(
            demo_ids=(),
            requested_k=0,
            actual_k=0,
            shortfall=0,
            selector_name=selector_name,
            seed=seed,
            candidates=(),
            metadata={"presentation_order": presentation_order},
        )

    filtered = apply_shared_filters(
        query,
        bank_view,
        exclude_query_id=exclude_query_id,
        exclude_query_group=exclude_query_group,
        exclude_ids=exclude_ids,
        sources=sources,
        splits=splits,
        subsets=subsets,
    )
    raw = selector.select(query, filtered, k=k, seed=seed)
    valid_ids = set(filtered.ids())

    if isinstance(raw, SelectionResult):
        candidates = raw.candidates
        raw_ids = list(raw.demo_ids)
        meta = dict(raw.metadata)
        req_k = k
    else:
        raw_ids = [str(x) for x in raw]
        candidates = tuple(
            SelectionCandidate(
                demo_id=did,
                score=float(len(raw_ids) - idx),
                rank=idx + 1,
                source=filtered.get(did).source if did in valid_ids else "",
            )
            for idx, did in enumerate(raw_ids)
            if did in valid_ids
        )
        meta = {}
        req_k = k

    # Plugins can return duplicate or ineligible IDs.
    deduped: list[str] = []
    seen: set[str] = set()
    for did in raw_ids:
        if did in valid_ids and did not in seen:
            seen.add(did)
            deduped.append(did)
        if len(deduped) >= req_k:
            break

    # Presentation order must preserve the selected set.
    ordered_ids = apply_presentation_order(
        deduped,
        strategy=presentation_order,
        scores=score_map_from_candidates(candidates),
        seed=seed,
        query_id=query.id,
    )
    actual_k = len(ordered_ids)
    shortfall = max(0, req_k - actual_k)
    meta["presentation_order"] = presentation_order
    meta["pre_order_demo_ids"] = list(deduped)
    return SelectionResult(
        demo_ids=ordered_ids,
        requested_k=req_k,
        actual_k=actual_k,
        shortfall=shortfall,
        selector_name=selector_name,
        seed=seed,
        candidates=candidates,
        metadata=meta,
    )


class FixedSelector:
    """Keep eligible IDs in their configured order."""

    def __init__(self, demo_ids: Sequence[str], *, name: str = "fixed") -> None:
        self.demo_ids = tuple(str(x) for x in demo_ids)
        self.name = name

    def select(
        self,
        query: Query,
        bank_view: BankView,
        *,
        k: int,
        seed: int | None = None,
    ) -> SelectionResult:
        available = set(bank_view.ids())
        selected: list[str] = []
        candidates: list[SelectionCandidate] = []
        for idx, did in enumerate(self.demo_ids):
            if did in available and did not in selected:
                candidates.append(
                    SelectionCandidate(
                        demo_id=did,
                        score=float(len(self.demo_ids) - idx),
                        rank=len(candidates) + 1,
                        source=bank_view.get(did).source,
                    )
                )
                if len(selected) < k:
                    selected.append(did)
        return SelectionResult(
            demo_ids=tuple(selected),
            requested_k=k,
            actual_k=len(selected),
            shortfall=max(0, k - len(selected)),
            selector_name=self.name,
            seed=seed,
            candidates=tuple(candidates),
            metadata={"configured_demo_ids": list(self.demo_ids)},
        )


class ManualSelector(FixedSelector):
    """Apply bank filters to user-selected demonstrations."""

    def __init__(self, demo_ids: Sequence[str]) -> None:
        super().__init__(demo_ids, name="manual")


class RandomSelector:
    """Sample demonstrations with a per-query seed."""

    def __init__(self, *, name: str = "random") -> None:
        self.name = name

    def select(
        self,
        query: Query,
        bank_view: BankView,
        *,
        k: int,
        seed: int | None = None,
    ) -> SelectionResult:
        records = bank_view.all()
        ids = [r.id for r in records]
        rng = random.Random(_query_seed(seed, query.id, salt=self.name))
        shuffled = list(ids)
        rng.shuffle(shuffled)
        chosen = shuffled[: min(k, len(shuffled))]
        candidates = tuple(
            SelectionCandidate(
                demo_id=did,
                score=float(len(shuffled) - idx) / max(1, len(shuffled)),
                rank=idx + 1,
                source=bank_view.get(did).source,
            )
            for idx, did in enumerate(shuffled[: max(k, 20)])
        )
        return SelectionResult(
            demo_ids=tuple(chosen),
            requested_k=k,
            actual_k=len(chosen),
            shortfall=max(0, k - len(chosen)),
            selector_name=self.name,
            seed=seed,
            candidates=candidates,
        )


class TextSimilaritySelector:
    """Rank demonstrations by text similarity."""

    def __init__(
        self,
        *,
        encoder: TextEncoder | None = None,
        cache: EmbeddingCache | None = None,
        index_type: str = "exact",
        max_candidates: int = 50,
    ) -> None:
        self.encoder: TextEncoder = encoder or HashTextEncoder()
        self.cache = cache or EmbeddingCache()
        self.index_type = index_type
        self.max_candidates = int(max_candidates)
        self.name = f"text_sim:{self.encoder.name}"

    def select(
        self,
        query: Query,
        bank_view: BankView,
        *,
        k: int,
        seed: int | None = None,
    ) -> SelectionResult:
        records = bank_view.all()
        if not records:
            return SelectionResult((), k, 0, k, self.name, seed)
        bank_vecs, q_vec = _encode_text_records(self.encoder, self.cache, records, query)
        index = build_vector_index([r.id for r in records], bank_vecs, index_type=self.index_type)
        ranked = index.search(q_vec, top_k=max(k, self.max_candidates))
        chosen = tuple(did for did, _ in ranked[:k])
        candidates = tuple(
            SelectionCandidate(
                demo_id=did,
                score=score,
                rank=idx + 1,
                source=bank_view.get(did).source,
                details={"text_sim": score},
            )
            for idx, (did, score) in enumerate(ranked[: max(k, self.max_candidates)])
        )
        return SelectionResult(
            demo_ids=chosen,
            requested_k=k,
            actual_k=len(chosen),
            shortfall=max(0, k - len(chosen)),
            selector_name=self.name,
            seed=seed,
            candidates=candidates,
        )


class ImageSimilaritySelector:
    """Rank images by similarity using CLIP by default."""

    def __init__(
        self,
        *,
        encoder: ImageEncoder | None = None,
        cache: EmbeddingCache | None = None,
        index_type: str = "exact",
        max_candidates: int = 50,
    ) -> None:
        self._encoder = encoder
        self.cache = cache or EmbeddingCache()
        self.index_type = index_type
        self.max_candidates = int(max_candidates)
        self.name = f"image_sim:{encoder.name if encoder else 'clip'}"

    @property
    def encoder(self) -> ImageEncoder:
        if self._encoder is None:
            self._encoder = _lazy_default_image_encoder()
            self.name = f"image_sim:{self._encoder.name}"
        return self._encoder

    def select(
        self,
        query: Query,
        bank_view: BankView,
        *,
        k: int,
        seed: int | None = None,
    ) -> SelectionResult:
        records = [r for r in bank_view.all() if r.has_images]
        if not records or not query.has_images:
            return SelectionResult((), k, 0, k, self.name, seed)
        bank_vecs, q_vec = _encode_image_records(self.encoder, self.cache, records, query)
        index = build_vector_index([r.id for r in records], bank_vecs, index_type=self.index_type)
        ranked = index.search(q_vec, top_k=max(k, self.max_candidates))
        chosen = tuple(did for did, _ in ranked[:k])
        candidates = tuple(
            SelectionCandidate(
                demo_id=did,
                score=score,
                rank=idx + 1,
                source=bank_view.get(did).source,
                details={"image_sim": score},
            )
            for idx, (did, score) in enumerate(ranked[: max(k, self.max_candidates)])
        )
        return SelectionResult(
            demo_ids=chosen,
            requested_k=k,
            actual_k=len(chosen),
            shortfall=max(0, k - len(chosen)),
            selector_name=self.name,
            seed=seed,
            candidates=candidates,
        )


class WeightedFusionSelector:
    """Combine image and text scores with separate embedding caches."""

    def __init__(
        self,
        *,
        image_encoder: ImageEncoder | None = None,
        text_encoder: TextEncoder | None = None,
        image_weight: float = 0.5,
        text_weight: float = 0.5,
        cache: EmbeddingCache | None = None,
        max_candidates: int = 50,
    ) -> None:
        if image_weight < 0 or text_weight < 0 or (image_weight + text_weight) <= 0:
            raise SelectionError("image_weight and text_weight must be >= 0 with positive sum.")
        self._image_encoder = image_encoder
        self.text_encoder: TextEncoder = text_encoder or HashTextEncoder()
        total = float(image_weight + text_weight)
        self.image_weight = float(image_weight) / total
        self.text_weight = float(text_weight) / total
        self.cache = cache or EmbeddingCache()
        self.max_candidates = int(max_candidates)
        self.name = "weighted_fusion"

    @property
    def image_encoder(self) -> ImageEncoder:
        if self._image_encoder is None:
            self._image_encoder = _lazy_default_image_encoder()
        return self._image_encoder

    def select(
        self,
        query: Query,
        bank_view: BankView,
        *,
        k: int,
        seed: int | None = None,
    ) -> SelectionResult:
        records = bank_view.all()
        if not records:
            return SelectionResult((), k, 0, k, self.name, seed)

        text_scores: dict[str, float] = {}
        if self.text_weight > 0:
            t_bank, t_q = _encode_text_records(self.text_encoder, self.cache, records, query)
            t_sims = t_bank @ t_q
            text_scores = {r.id: float(t_sims[i]) for i, r in enumerate(records)}

        image_scores: dict[str, float] = {}
        if self.image_weight > 0 and query.has_images:
            img_records = [r for r in records if r.has_images]
            if img_records:
                i_bank, i_q = _encode_image_records(self.image_encoder, self.cache, img_records, query)
                i_sims = i_bank @ i_q
                image_scores = {r.id: float(i_sims[i]) for i, r in enumerate(img_records)}

        fused: list[tuple[str, float, float, float]] = []
        for r in records:
            i_s = image_scores.get(r.id, 0.0)
            t_s = text_scores.get(r.id, 0.0)
            if self.image_weight > 0 and query.has_images and r.has_images:
                score = self.image_weight * i_s + self.text_weight * t_s
            else:
                score = t_s if self.text_weight > 0 else i_s
            fused.append((r.id, score, i_s, t_s))

        fused.sort(key=lambda item: (-item[1], item[0]))
        chosen = tuple(item[0] for item in fused[:k])
        candidates = tuple(
            SelectionCandidate(
                demo_id=did,
                score=score,
                rank=idx + 1,
                source=bank_view.get(did).source,
                details={"image_sim": i_s, "text_sim": t_s},
            )
            for idx, (did, score, i_s, t_s) in enumerate(fused[: max(k, self.max_candidates)])
        )
        return SelectionResult(
            demo_ids=chosen,
            requested_k=k,
            actual_k=len(chosen),
            shortfall=max(0, k - len(chosen)),
            selector_name=self.name,
            seed=seed,
            candidates=candidates,
            metadata={"image_weight": self.image_weight, "text_weight": self.text_weight},
        )


class MMICESSelector:
    """Retrieve by image similarity, then rerank by question similarity."""

    def __init__(
        self,
        *,
        image_encoder: ImageEncoder | None = None,
        text_encoder: TextEncoder | None = None,
        recall_k: int = 20,
        cache: EmbeddingCache | None = None,
        index_type: str = "exact",
    ) -> None:
        self._image_encoder = image_encoder
        self.text_encoder: TextEncoder = text_encoder or HashTextEncoder()
        self.recall_k = int(recall_k)
        self.cache = cache or EmbeddingCache()
        self.index_type = index_type
        self.name = "mmices"

    @property
    def image_encoder(self) -> ImageEncoder:
        if self._image_encoder is None:
            self._image_encoder = _lazy_default_image_encoder()
        return self._image_encoder

    def select(
        self,
        query: Query,
        bank_view: BankView,
        *,
        k: int,
        seed: int | None = None,
    ) -> SelectionResult:
        records = [r for r in bank_view.all() if r.has_images]
        if not records or not query.has_images:
            return TextSimilaritySelector(
                encoder=self.text_encoder,
                cache=self.cache,
                index_type=self.index_type,
            ).select(query, bank_view, k=k, seed=seed)

        img_bank, img_q = _encode_image_records(self.image_encoder, self.cache, records, query)
        img_index = build_vector_index([r.id for r in records], img_bank, index_type=self.index_type)
        m = max(k, self.recall_k)
        recalled = img_index.search(img_q, top_k=m)
        recalled_img_score = {did: score for did, score in recalled}
        recalled_records = [bank_view.get(did) for did, _ in recalled]

        txt_bank, txt_q = _encode_text_records(self.text_encoder, self.cache, recalled_records, query)
        txt_sims = txt_bank @ txt_q
        reranked = [
            (r.id, float(txt_sims[i]), recalled_img_score[r.id])
            for i, r in enumerate(recalled_records)
        ]
        reranked.sort(key=lambda item: (-item[1], -item[2], item[0]))

        chosen = tuple(item[0] for item in reranked[:k])
        candidates = tuple(
            SelectionCandidate(
                demo_id=did,
                score=txt_s,
                rank=idx + 1,
                source=bank_view.get(did).source,
                details={"text_rerank_sim": txt_s, "image_recall_sim": img_s},
            )
            for idx, (did, txt_s, img_s) in enumerate(reranked)
        )
        return SelectionResult(
            demo_ids=chosen,
            requested_k=k,
            actual_k=len(chosen),
            shortfall=max(0, k - len(chosen)),
            selector_name=self.name,
            seed=seed,
            candidates=candidates,
            metadata={"recall_k": m, "recalled_ids": [did for did, _ in recalled]},
        )


class DiversitySelector:
    """Balance relevance and diversity with maximal marginal relevance."""

    def __init__(
        self,
        *,
        modality: str = "text",
        text_encoder: TextEncoder | None = None,
        image_encoder: ImageEncoder | None = None,
        lambda_mult: float = 0.5,
        candidate_pool_k: int = 50,
        cache: EmbeddingCache | None = None,
    ) -> None:
        if not (0.0 <= lambda_mult <= 1.0):
            raise SelectionError(f"lambda_mult must be in [0, 1], got {lambda_mult}")
        self.modality = modality
        self.text_encoder: TextEncoder = text_encoder or HashTextEncoder()
        self._image_encoder = image_encoder
        self.lambda_mult = float(lambda_mult)
        self.candidate_pool_k = int(candidate_pool_k)
        self.cache = cache or EmbeddingCache()
        self.name = f"diversity_mmr:{modality}"

    @property
    def image_encoder(self) -> ImageEncoder:
        if self._image_encoder is None:
            self._image_encoder = _lazy_default_image_encoder()
        return self._image_encoder

    def _compute_embeddings(
        self,
        records: list[DemoRecord],
        query: Query,
    ) -> tuple[list[DemoRecord], np.ndarray, np.ndarray]:
        if self.modality == "text":
            bank_v, q_v = _encode_text_records(self.text_encoder, self.cache, records, query)
            return records, bank_v, q_v
        if self.modality == "image":
            img_recs = [r for r in records if r.has_images]
            if not img_recs or not query.has_images:
                return [], np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.float32)
            bank_v, q_v = _encode_image_records(self.image_encoder, self.cache, img_recs, query)
            return img_recs, bank_v, q_v
        if self.modality == "fusion":
            img_recs = [r for r in records if r.has_images] if query.has_images else []
            if img_recs:
                t_bank, t_q = _encode_text_records(self.text_encoder, self.cache, img_recs, query)
                i_bank, i_q = _encode_image_records(self.image_encoder, self.cache, img_recs, query)
                bank_v = np.concatenate([i_bank, t_bank], axis=1) / np.sqrt(2.0)
                q_v = np.concatenate([i_q, t_q], axis=0) / np.sqrt(2.0)
                return img_recs, bank_v.astype(np.float32), q_v.astype(np.float32)
            bank_v, q_v = _encode_text_records(self.text_encoder, self.cache, records, query)
            return records, bank_v, q_v
        raise SelectionError(f"Unsupported modality for DiversitySelector: {self.modality!r}")

    def select(
        self,
        query: Query,
        bank_view: BankView,
        *,
        k: int,
        seed: int | None = None,
    ) -> SelectionResult:
        records = bank_view.all()
        if not records:
            return SelectionResult((), k, 0, k, self.name, seed)

        usable, bank_vecs, q_vec = self._compute_embeddings(records, query)
        if not usable:
            return SelectionResult((), k, 0, k, self.name, seed)

        rel_scores = bank_vecs @ q_vec
        pool_size = min(len(usable), max(k, self.candidate_pool_k))
        ranked_indices = sorted(
            range(len(usable)),
            key=lambda i: (-float(rel_scores[i]), usable[i].id),
        )[:pool_size]

        pool_vecs = bank_vecs[ranked_indices]
        pool_rel = rel_scores[ranked_indices]
        pairwise = pool_vecs @ pool_vecs.T

        selected_local: list[int] = []
        selected_mmr_scores: dict[int, float] = {}
        remaining = list(range(len(ranked_indices)))

        while remaining and len(selected_local) < k:
            if not selected_local:
                best = max(remaining, key=lambda idx: (float(pool_rel[idx]), -idx))
                mmr_val = float(pool_rel[best])
            else:
                best = -1
                best_val = -1e18
                for idx in remaining:
                    max_redundancy = max(float(pairwise[idx, s]) for s in selected_local)
                    val = self.lambda_mult * float(pool_rel[idx]) - (1.0 - self.lambda_mult) * max_redundancy
                    if val > best_val + 1e-12 or (abs(val - best_val) <= 1e-12 and (best == -1 or idx < best)):
                        best_val = val
                        best = idx
                mmr_val = best_val
            selected_local.append(best)
            selected_mmr_scores[best] = mmr_val
            remaining.remove(best)

        chosen_ids = tuple(usable[ranked_indices[i]].id for i in selected_local)
        candidates: list[SelectionCandidate] = []
        rank_counter = 1
        for local_idx in selected_local:
            rec = usable[ranked_indices[local_idx]]
            candidates.append(
                SelectionCandidate(
                    demo_id=rec.id,
                    score=selected_mmr_scores[local_idx],
                    rank=rank_counter,
                    source=rec.source,
                    details={"relevance": float(pool_rel[local_idx]), "mmr": selected_mmr_scores[local_idx]},
                )
            )
            rank_counter += 1
        for local_idx in remaining[: max(0, 20 - len(candidates))]:
            rec = usable[ranked_indices[local_idx]]
            candidates.append(
                SelectionCandidate(
                    demo_id=rec.id,
                    score=float(pool_rel[local_idx]),
                    rank=rank_counter,
                    source=rec.source,
                    details={"relevance": float(pool_rel[local_idx])},
                )
            )
            rank_counter += 1

        return SelectionResult(
            demo_ids=chosen_ids,
            requested_k=k,
            actual_k=len(chosen_ids),
            shortfall=max(0, k - len(chosen_ids)),
            selector_name=self.name,
            seed=seed,
            candidates=tuple(candidates),
            metadata={"lambda_mult": self.lambda_mult},
        )


class QuotaCompositeSelector:
    """Allocate per-query demonstration quotas across sources."""

    def __init__(
        self,
        quotas: Sequence[dict[str, Any]],
        *,
        default_selector: Selector | None = None,
        name: str = "quota_composite",
    ) -> None:
        if not quotas:
            raise SelectionError("QuotaCompositeSelector requires at least one quota slot.")
        self.quotas = [dict(q) for q in quotas]
        for slot in self.quotas:
            if type(slot.get("k")) is not int or slot["k"] < 0:
                raise SelectionError("Every quota needs a non-negative integer k.")
        self.default_selector: Selector = default_selector or RandomSelector()
        self.name = name

    def validate_k(self, k: int) -> None:
        total = sum(slot["k"] for slot in self.quotas)
        if total != k:
            raise SelectionError(f"Quota total {total} does not match requested k={k}.")

    def select(
        self,
        query: Query,
        bank_view: BankView,
        *,
        k: int,
        seed: int | None = None,
    ) -> SelectionResult:
        selected_ids: list[str] = []
        used_ids: set[str] = set()
        candidates: list[SelectionCandidate] = []
        slot_reports: list[dict[str, Any]] = []
        self.validate_k(k)

        for slot_idx, slot in enumerate(self.quotas):
            slot_k = int(slot["k"])
            sources = slot.get("sources")
            if sources is None and slot.get("source") is not None:
                sources = [slot["source"]]
            splits = [slot["split"]] if slot.get("split") else slot.get("splits")
            subsets = [slot["subset"]] if slot.get("subset") else slot.get("subsets")
            sub_selector: Selector = slot.get("selector") or self.default_selector

            sub_view = bank_view.filter(
                exclude_ids=list(used_ids),
                sources=sources,
                splits=splits,
                subsets=subsets,
            )
            slot_seed = None if seed is None else int(seed) + slot_idx * 1009
            sub_res = run_selector(
                sub_selector,
                query,
                sub_view,
                k=slot_k,
                seed=slot_seed,
                exclude_query_id=False,
                exclude_query_group=False,
            )
            for did in sub_res.demo_ids:
                if did not in used_ids:
                    used_ids.add(did)
                    selected_ids.append(did)
            for c in sub_res.candidates:
                candidates.append(
                    SelectionCandidate(
                        demo_id=c.demo_id,
                        score=c.score,
                        rank=len(candidates) + 1,
                        source=c.source,
                        details={**c.details, "slot": slot_idx},
                    )
                )
            slot_reports.append(
                {
                    "slot": slot_idx,
                    "sources": sources,
                    "requested_k": slot_k,
                    "actual_k": sub_res.actual_k,
                    "shortfall": sub_res.shortfall,
                    "demo_ids": list(sub_res.demo_ids),
                }
            )

        return SelectionResult(
            demo_ids=tuple(selected_ids),
            requested_k=k,
            actual_k=len(selected_ids),
            shortfall=max(0, k - len(selected_ids)),
            selector_name=self.name,
            seed=seed,
            candidates=tuple(candidates),
            metadata={"slots": slot_reports},
        )


def build_selector_from_config(
    cfg: dict[str, Any] | Selector | None,
    *,
    cache: EmbeddingCache | None = None,
) -> Selector:
    """Accept a selector instance or construct one from configuration."""
    if cfg is None:
        return RandomSelector()
    if isinstance(cfg, Selector) and not isinstance(cfg, dict):
        return cfg
    assert isinstance(cfg, dict)
    sel_type = str(cfg.get("type", cfg.get("name", "random")))
    shared_cache = cache or EmbeddingCache(cfg.get("cache_dir"))

    def _build_text_enc(enc_cfg: Any) -> TextEncoder | None:
        if enc_cfg is None:
            return None
        if isinstance(enc_cfg, str):
            return default_registry.create("text_encoder", enc_cfg)
        if isinstance(enc_cfg, dict):
            ec = dict(enc_cfg)
            etype = ec.pop("type", ec.pop("name", "hash"))
            return default_registry.create("text_encoder", etype, **ec)
        return enc_cfg

    def _build_image_enc(enc_cfg: Any) -> ImageEncoder | None:
        if enc_cfg is None:
            return None
        from ..encoders import get_image_encoder

        if isinstance(enc_cfg, str):
            return get_image_encoder(enc_cfg)
        if isinstance(enc_cfg, dict):
            ec = dict(enc_cfg)
            etype = ec.pop("type", ec.pop("name", "clip"))
            return get_image_encoder(etype, **ec)
        return enc_cfg

    if sel_type == "fixed":
        return FixedSelector(cfg.get("demo_ids", ()))
    if sel_type == "manual":
        return ManualSelector(cfg.get("demo_ids", ()))
    if sel_type == "random":
        return RandomSelector()
    if sel_type in ("text_sim", "text_knn"):
        return TextSimilaritySelector(
            encoder=_build_text_enc(cfg.get("text_encoder", cfg.get("encoder"))),
            cache=shared_cache,
            index_type=str(cfg.get("index_type", "exact")),
        )
    if sel_type in ("image_sim", "image_knn"):
        return ImageSimilaritySelector(
            encoder=_build_image_enc(cfg.get("image_encoder", cfg.get("encoder"))),
            cache=shared_cache,
            index_type=str(cfg.get("index_type", "exact")),
        )
    if sel_type in ("weighted_fusion", "fusion"):
        return WeightedFusionSelector(
            image_encoder=_build_image_enc(cfg.get("image_encoder")),
            text_encoder=_build_text_enc(cfg.get("text_encoder")),
            image_weight=float(cfg.get("image_weight", 0.5)),
            text_weight=float(cfg.get("text_weight", 0.5)),
            cache=shared_cache,
        )
    if sel_type == "mmices":
        return MMICESSelector(
            image_encoder=_build_image_enc(cfg.get("image_encoder")),
            text_encoder=_build_text_enc(cfg.get("text_encoder")),
            recall_k=int(cfg.get("recall_k", 20)),
            cache=shared_cache,
            index_type=str(cfg.get("index_type", "exact")),
        )
    if sel_type in ("diversity", "mmr"):
        return DiversitySelector(
            modality=str(cfg.get("modality", "text")),
            text_encoder=_build_text_enc(cfg.get("text_encoder")),
            image_encoder=_build_image_enc(cfg.get("image_encoder")),
            lambda_mult=float(cfg.get("lambda_mult", 0.5)),
            candidate_pool_k=int(cfg.get("candidate_pool_k", 50)),
            cache=shared_cache,
        )
    if sel_type in ("quota", "quota_composite", "mixed"):
        quotas_raw = cfg.get("quotas", ())
        parsed_slots: list[dict[str, Any]] = []
        for slot in quotas_raw:
            s = dict(slot)
            if "selector" in s and isinstance(s["selector"], dict):
                s["selector"] = build_selector_from_config(s["selector"], cache=shared_cache)
            parsed_slots.append(s)
        default_sub = (
            build_selector_from_config(cfg["default_selector"], cache=shared_cache)
            if "default_selector" in cfg
            else RandomSelector()
        )
        return QuotaCompositeSelector(parsed_slots, default_selector=default_sub)
    if default_registry.has("selector", sel_type):
        params = {k: v for k, v in cfg.items() if k not in ("type", "name", "cache_dir")}
        return default_registry.create("selector", sel_type, **params)
    raise SelectionError(f"Unknown selector type: {sel_type!r}")


default_registry.register("selector", "fixed", FixedSelector)
default_registry.register("selector", "manual", ManualSelector)
default_registry.register("selector", "random", RandomSelector)
default_registry.register("selector", "text_sim", TextSimilaritySelector)
default_registry.register("selector", "text_knn", TextSimilaritySelector)
default_registry.register("selector", "image_sim", ImageSimilaritySelector)
default_registry.register("selector", "image_knn", ImageSimilaritySelector)
default_registry.register("selector", "weighted_fusion", WeightedFusionSelector)
default_registry.register("selector", "fusion", WeightedFusionSelector)
default_registry.register("selector", "mmices", MMICESSelector)
default_registry.register("selector", "diversity", DiversitySelector)
default_registry.register("selector", "mmr", DiversitySelector)
default_registry.register("selector", "quota", QuotaCompositeSelector)
default_registry.register("selector", "quota_composite", QuotaCompositeSelector)
