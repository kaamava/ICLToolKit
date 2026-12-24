from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..backends import build_backend_from_config
from ..core.exceptions import SelectionError
from ..core.fingerprint import fingerprint
from ..core.protocols import ModelBackend, Selector
from ..core.types import (
    BankRef,
    ContentPart,
    DemoRecord,
    Episode,
    PredictionRecord,
    PromptConfig,
    Query,
    RenderedRequest,
    TransformRecord,
    append_missing_choices,
    with_choices,
)
from ..data.bank import DemoBank
from ..prompts.renderer import (
    PromptRenderer,
    TraceMode,
    compute_episode_fingerprint,
)
from ..retrieval.selectors import ManualSelector, build_selector_from_config, run_selector


def _coerce_query(
    *,
    text: str | None = None,
    image: str | Path | Sequence[str | Path] | None = None,
    question: str | None = None,
    parts: Sequence[ContentPart | dict[str, Any]] | None = None,
    query: Query | None = None,
    query_id: str | None = None,
    group_id: str | None = None,
    choices: dict[str, str] | None = None,
    task_type: str = "generic",
    metadata: dict[str, Any] | None = None,
) -> Query:
    if query is not None:
        return query
    part_list: list[ContentPart] = []
    if parts is not None:
        for p in parts:
            part_list.append(p if isinstance(p, ContentPart) else ContentPart.from_dict(p))
    else:
        if image is not None:
            if isinstance(image, (str, Path)):
                part_list.append(ContentPart.from_image(image))
            else:
                for img in image:
                    part_list.append(ContentPart.from_image(img))
        body_text = question if question is not None else text
        if body_text is not None or choices:
            body = str(body_text) if body_text is not None else ""
            part_list.append(ContentPart.from_text(with_choices(body, choices or {})))
    if parts is not None and choices:
        part_list = list(append_missing_choices(tuple(part_list), choices))
    if not part_list:
        raise ValueError("Provide one of `text`, `image`/`question`, `parts`, or `query`.")
    qid = query_id or fingerprint(
        {"parts": [p.to_dict() for p in part_list]},
        prefix="q_",
        length=12,
    )
    return Query(
        id=qid,
        parts=tuple(part_list),
        group_id=group_id,
        choices=dict(choices or {}),
        task_type=task_type,
        metadata=dict(metadata or {}),
    )


class ICLPipeline:
    """Prepare, inspect, edit, and run a single episode."""

    def __init__(
        self,
        *,
        bank: DemoBank | BankRef,
        selector: Selector | dict[str, Any] | None = None,
        backend: ModelBackend | dict[str, Any] | None = None,
        prompt_config: PromptConfig | dict[str, Any] | None = None,
        renderer: PromptRenderer | None = None,
    ) -> None:
        self.bank: DemoBank = bank if isinstance(bank, DemoBank) else DemoBank.from_ref(bank)
        self.selector: Selector = build_selector_from_config(selector)
        self.backend: ModelBackend | None = (
            build_backend_from_config(backend) if backend is not None else None
        )
        self.prompt_config: PromptConfig = (
            prompt_config
            if isinstance(prompt_config, PromptConfig)
            else PromptConfig.from_dict(prompt_config)
        )
        self.renderer: PromptRenderer = renderer or PromptRenderer()

    def prepare(
        self,
        *,
        text: str | None = None,
        image: str | Path | Sequence[str | Path] | None = None,
        question: str | None = None,
        parts: Sequence[ContentPart | dict[str, Any]] | None = None,
        query: Query | None = None,
        query_id: str | None = None,
        group_id: str | None = None,
        choices: dict[str, str] | None = None,
        task_type: str = "generic",
        k: int = 2,
        seed: int | None = 42,
        demo_ids: Sequence[str] | None = None,
        selector: Selector | None = None,
        prompt_config: PromptConfig | None = None,
        episode_id: str | None = None,
        dataset_name: str | None = None,
        native_index: str | int | None = None,
        exclude_ids: Sequence[str] = (),
        sources: Sequence[str] | None = None,
        splits: Sequence[str] | None = None,
        subsets: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Episode:
        """Freeze the selected demonstrations without invoking the model."""
        q = _coerce_query(
            text=text,
            image=image,
            question=question,
            parts=parts,
            query=query,
            query_id=query_id,
            group_id=group_id,
            choices=choices,
            task_type=task_type,
            metadata=metadata,
        )
        cfg = prompt_config or self.prompt_config
        active_selector = ManualSelector(demo_ids) if demo_ids is not None else (selector or self.selector)
        req_k = len(demo_ids) if demo_ids is not None else int(k)

        sel_res = run_selector(
            active_selector,
            q,
            self.bank.view(),
            k=req_k,
            seed=seed,
            presentation_order=cfg.presentation_order,
            exclude_ids=exclude_ids,
            sources=sources,
            splits=splits,
            subsets=subsets,
        )
        demos = tuple(self.bank.get(did) for did in sel_res.demo_ids)
        rendered = self.renderer.render(q, demos, cfg, trace_mode="off")
        ep_fp = compute_episode_fingerprint(
            query_id=q.id,
            bank_version=self.bank.version,
            demos=demos,
            seed=seed,
            actual_k=sel_res.actual_k,
            transforms=(),
            request_fingerprint=rendered.request_fingerprint,
        )
        ep_id = episode_id or f"ep_{q.id}_k{req_k}_s{seed if seed is not None else 'none'}"
        return Episode(
            episode_id=ep_id,
            query=q,
            demos=demos,
            bank_version=self.bank.version,
            selector_name=sel_res.selector_name,
            requested_k=sel_res.requested_k,
            actual_k=sel_res.actual_k,
            shortfall=sel_res.shortfall,
            seed=seed,
            prompt_config=cfg,
            request_fingerprint=rendered.request_fingerprint,
            episode_fingerprint=ep_fp,
            version=1,
            candidates=sel_res.candidates,
            dataset_name=dataset_name,
            native_index=native_index,
            metadata={
                **(metadata or {}),
                "selection_metadata": sel_res.metadata,
                "selection_filters": {
                    "exclude_ids": list(exclude_ids),
                    "sources": list(sources) if sources is not None else None,
                    "splits": list(splits) if splits is not None else None,
                    "subsets": list(subsets) if subsets is not None else None,
                },
            },
        )

    def preview(
        self,
        episode: Episode,
        *,
        prompt_format: str | None = None,
        trace_mode: TraceMode = "summary",
    ) -> RenderedRequest:
        """Render an episode locally without running inference."""
        cfg = episode.prompt_config
        if prompt_format is not None and prompt_format != cfg.format:
            d = cfg.to_dict()
            d["format"] = prompt_format
            cfg = PromptConfig.from_dict(d)
        return self.renderer.render(episode.query, episode.demos, cfg, trace_mode=trace_mode)

    def predict(
        self,
        episode: Episode,
        *,
        backend: ModelBackend | None = None,
        trace_mode: TraceMode = "off",
    ) -> PredictionRecord:
        """Run inference using the frozen demonstrations."""
        active_backend = backend or self.backend
        if active_backend is None:
            raise ValueError("No ModelBackend configured for ICLPipeline.predict().")
        rendered = self.renderer.render(
            episode.query,
            episode.demos,
            episode.prompt_config,
            trace_mode=trace_mode,
        )
        return active_backend.generate(episode, rendered)

    def edit_episode(
        self,
        episode: Episode,
        *,
        demo_ids: Sequence[str] | None = None,
        demos: Sequence[DemoRecord] | None = None,
        prompt_config: PromptConfig | None = None,
        transform_name: str = "manual_edit",
        transform_details: dict[str, Any] | None = None,
    ) -> Episode:
        """Create a new episode version and invalidate earlier predictions."""
        if demos is not None:
            if demo_ids is not None:
                raise SelectionError("Pass either demos or demo_ids.")
            demo_ids = [d.id for d in demos]
        if demo_ids is not None:
            sel_res = run_selector(
                ManualSelector(demo_ids),
                episode.query,
                self.bank.view(),
                k=len(demo_ids),
                seed=episode.seed,
                presentation_order="as_selected",
                **episode.selection_filters,
            )
            new_demos = tuple(self.bank.get(did) for did in sel_res.demo_ids)
            if demos is not None and tuple(demos) != new_demos:
                raise SelectionError("Edited demos must be distinct, eligible, unmodified bank records.")
        else:
            new_demos = episode.demos

        cfg = prompt_config or episode.prompt_config
        rendered = self.renderer.render(episode.query, new_demos, cfg, trace_mode="off")
        tr = TransformRecord(
            name=transform_name,
            params={"demo_ids": [d.id for d in new_demos]},
            details=dict(transform_details or {"before_demo_ids": list(episode.demo_ids)}),
        )
        transforms = episode.transforms + (tr,)
        ep_fp = compute_episode_fingerprint(
            query_id=episode.query.id,
            bank_version=episode.bank_version,
            demos=new_demos,
            seed=episode.seed,
            actual_k=len(new_demos),
            transforms=transforms,
            request_fingerprint=rendered.request_fingerprint,
        )
        return Episode(
            episode_id=episode.episode_id,
            query=episode.query,
            demos=new_demos,
            bank_version=episode.bank_version,
            selector_name=episode.selector_name,
            requested_k=len(new_demos),
            actual_k=len(new_demos),
            shortfall=0,
            seed=episode.seed,
            prompt_config=cfg,
            request_fingerprint=rendered.request_fingerprint,
            episode_fingerprint=ep_fp,
            version=episode.version + 1,
            parent_episode_id=episode.episode_id,
            parent_fingerprint=episode.episode_fingerprint,
            transforms=transforms,
            candidates=episode.candidates,
            dataset_name=episode.dataset_name,
            native_index=episode.native_index,
            metadata=dict(episode.metadata),
        )

    def add_demo(self, episode: Episode, demo_id: str, *, position: int | None = None) -> Episode:
        ids = list(episode.demo_ids)
        if demo_id in ids:
            return episode
        if position is None or position >= len(ids):
            ids.append(demo_id)
        else:
            ids.insert(max(0, position), demo_id)
        return self.edit_episode(
            episode,
            demo_ids=ids,
            transform_name="manual_add",
            transform_details={"added": demo_id, "position": position},
        )

    def remove_demo(
        self,
        episode: Episode,
        *,
        index: int | None = None,
        demo_id: str | None = None,
    ) -> Episode:
        ids = list(episode.demo_ids)
        removed: str | None = None
        if index is not None:
            if not (0 <= index < len(ids)):
                raise IndexError(f"Demo index {index} out of range (len={len(ids)}).")
            removed = ids.pop(index)
        elif demo_id is not None:
            if demo_id not in ids:
                raise KeyError(f"Demo ID {demo_id!r} not in episode.")
            ids.remove(demo_id)
            removed = demo_id
        else:
            raise ValueError("Provide either `index` or `demo_id` to remove_demo().")
        return self.edit_episode(
            episode,
            demo_ids=ids,
            transform_name="manual_remove",
            transform_details={"removed": removed},
        )

    def replace_demo(self, episode: Episode, index: int, new_demo_id: str) -> Episode:
        ids = list(episode.demo_ids)
        if not (0 <= index < len(ids)):
            raise IndexError(f"Demo index {index} out of range (len={len(ids)}).")
        old_id = ids[index]
        if new_demo_id in ids and ids[index] != new_demo_id:
            ids.remove(new_demo_id)
            index = min(index, len(ids))
            ids.insert(index, new_demo_id)
        else:
            ids[index] = new_demo_id
        return self.edit_episode(
            episode,
            demo_ids=ids,
            transform_name="manual_replace",
            transform_details={"index": index, "old_demo_id": old_id, "new_demo_id": new_demo_id},
        )

    def reorder_demos(self, episode: Episode, new_demo_ids: Sequence[str]) -> Episode:
        current = set(episode.demo_ids)
        proposed = list(new_demo_ids)
        if set(proposed) != current or len(proposed) != len(episode.demo_ids):
            raise ValueError(
                f"reorder_demos must contain the exact same demo IDs {list(episode.demo_ids)}, got {proposed}."
            )
        return self.edit_episode(
            episode,
            demo_ids=proposed,
            transform_name="manual_reorder",
            transform_details={"before_demo_ids": list(episode.demo_ids), "after_demo_ids": proposed},
        )
