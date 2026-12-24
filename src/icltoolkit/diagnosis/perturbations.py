from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from typing import Any

from ..core.types import (
    ContentPart,
    DemoRecord,
    Episode,
    EpisodePlan,
    EvalReport,
    TransformRecord,
)
from ..data.bank import DemoBankView
from ..retrieval.selectors import apply_shared_filters
from ..prompts.renderer import (
    PromptRenderer,
    compute_episode_fingerprint,
)

SUPPORTED_PERTURBATIONS = (
    "shuffle_order",
    "reverse_order",
    "swap_images",
    "swap_answers",
    "drop_demo_images",
)


def _det_rng(seed: int, salt: str, episode_id: str) -> random.Random:
    h = int(hashlib.sha256(f"diag:{seed}:{salt}:{episode_id}".encode("utf-8")).hexdigest()[:16], 16)
    return random.Random(h)


def _rebuild_episode(
    parent: Episode,
    new_demos: Sequence[DemoRecord],
    transform: TransformRecord,
    *,
    variant_suffix: str,
    renderer: PromptRenderer | None = None,
) -> Episode:
    renderer = renderer or PromptRenderer()
    demos_tuple = tuple(new_demos)
    rendered = renderer.render(parent.query, demos_tuple, parent.prompt_config, trace_mode="off")
    transforms = parent.transforms + (transform,)
    ep_fp = compute_episode_fingerprint(
        query_id=parent.query.id,
        bank_version=parent.bank_version,
        demos=demos_tuple,
        seed=parent.seed,
        actual_k=len(demos_tuple),
        transforms=transforms,
        request_fingerprint=rendered.request_fingerprint,
    )
    return Episode(
        episode_id=f"{parent.episode_id}__{variant_suffix}",
        query=parent.query,
        demos=demos_tuple,
        bank_version=parent.bank_version,
        selector_name=parent.selector_name,
        requested_k=parent.requested_k,
        actual_k=len(demos_tuple),
        shortfall=max(0, parent.requested_k - len(demos_tuple)),
        seed=parent.seed,
        prompt_config=parent.prompt_config,
        request_fingerprint=rendered.request_fingerprint,
        episode_fingerprint=ep_fp,
        version=parent.version + 1,
        parent_episode_id=parent.episode_id,
        parent_fingerprint=parent.episode_fingerprint,
        transforms=transforms,
        candidates=parent.candidates,
        dataset_name=parent.dataset_name,
        native_index=parent.native_index,
        metadata={**parent.metadata, "diagnostic_variant": variant_suffix},
    )


def apply_perturbation(
    episode: Episode,
    perturbation: str,
    *,
    seed: int = 42,
    fallback_bank_demos: Sequence[DemoRecord] | DemoBankView = (),
) -> Episode:
    """Create a diagnostic variant linked to its parent episode."""
    demos = list(episode.demos)
    if fallback_bank_demos and perturbation in ("swap_images", "swap_answers"):
        view = fallback_bank_demos if isinstance(fallback_bank_demos, DemoBankView) else DemoBankView(
            fallback_bank_demos, bank_version=episode.bank_version
        )
        fallback_bank_demos = apply_shared_filters(
            episode.query, view, **episode.selection_filters
        ).all()
    if perturbation not in SUPPORTED_PERTURBATIONS:
        raise ValueError(
            f"Unsupported diagnostic perturbation {perturbation!r}. "
            f"Supported: {SUPPORTED_PERTURBATIONS}"
        )

    if perturbation == "shuffle_order":
        new_demos = list(demos)
        if len(new_demos) >= 2:
            rng = _det_rng(seed, perturbation, episode.episode_id)
            orig_ids = [d.id for d in demos]
            for _ in range(16):
                rng.shuffle(new_demos)
                if [d.id for d in new_demos] != orig_ids:
                    break
            else:
                new_demos = new_demos[1:] + new_demos[:1]
        tr = TransformRecord(
            name="shuffle_order",
            params={"seed": seed},
            details={
                "before_demo_ids": [d.id for d in demos],
                "after_demo_ids": [d.id for d in new_demos],
            },
        )
        return _rebuild_episode(episode, new_demos, tr, variant_suffix="shuffle_order")

    if perturbation == "reverse_order":
        new_demos = list(reversed(demos))
        tr = TransformRecord(
            name="reverse_order",
            params={},
            details={
                "before_demo_ids": [d.id for d in demos],
                "after_demo_ids": [d.id for d in new_demos],
            },
        )
        return _rebuild_episode(episode, new_demos, tr, variant_suffix="reverse_order")

    if perturbation == "swap_images":
        demo_images = [list(d.image_paths) for d in demos]
        bank_img_pool = [
            p
            for bd in fallback_bank_demos
            for p in bd.image_paths
            if p not in {x for sub in demo_images for x in sub}
        ]
        new_demos = []
        swapped_log: list[dict[str, Any]] = []
        n = len(demos)
        for i, demo in enumerate(demos):
            if not demo.has_images:
                new_demos.append(demo)
                continue
            replacement_paths: list[str] = []
            if n >= 2:
                donor = demos[(i + 1) % n]
                donor_imgs = list(donor.image_paths)
                if donor_imgs and donor_imgs != list(demo.image_paths):
                    replacement_paths = donor_imgs
            if not replacement_paths and bank_img_pool:
                replacement_paths = [bank_img_pool[i % len(bank_img_pool)]]
            if not replacement_paths:
                replacement_paths = list(demo.image_paths)

            img_idx = 0
            new_parts: list[ContentPart] = []
            for p in demo.parts:
                if p.type == "image":
                    rep = replacement_paths[img_idx % len(replacement_paths)]
                    new_parts.append(ContentPart.from_image(rep))
                    img_idx += 1
                else:
                    new_parts.append(p)
            swapped_log.append(
                {
                    "demo_id": demo.id,
                    "before": list(demo.image_paths),
                    "after": [p.image_path for p in new_parts if p.type == "image"],
                }
            )
            new_demos.append(
                DemoRecord(
                    id=demo.id,
                    parts=tuple(new_parts),
                    answer=demo.answer,
                    source=demo.source,
                    split=demo.split,
                    subset=demo.subset,
                    group_id=demo.group_id,
                    task_type=demo.task_type,
                    choices=dict(demo.choices),
                    metadata=dict(demo.metadata),
                )
            )
        tr = TransformRecord(
            name="swap_images",
            params={"seed": seed},
            details={"swaps": swapped_log, "changed": any(x["before"] != x["after"] for x in swapped_log)},
        )
        return _rebuild_episode(episode, new_demos, tr, variant_suffix="swap_images")

    if perturbation == "swap_answers":
        answers = [d.answer for d in demos]
        bank_answers = sorted({bd.answer for bd in fallback_bank_demos if bd.answer})
        new_demos = []
        answer_log: list[dict[str, Any]] = []
        n = len(demos)
        for i, demo in enumerate(demos):
            new_ans = demo.answer
            if n >= 2:
                candidate = answers[(i + 1) % n]
                if candidate != demo.answer:
                    new_ans = candidate
            if new_ans == demo.answer:
                alt = [a for a in bank_answers if a != demo.answer]
                if alt:
                    rng = _det_rng(seed, f"ans:{i}", episode.episode_id)
                    new_ans = rng.choice(alt)
            answer_log.append({"demo_id": demo.id, "before": demo.answer, "after": new_ans})
            new_demos.append(
                DemoRecord(
                    id=demo.id,
                    parts=demo.parts,
                    answer=new_ans,
                    source=demo.source,
                    split=demo.split,
                    subset=demo.subset,
                    group_id=demo.group_id,
                    task_type=demo.task_type,
                    choices=dict(demo.choices),
                    metadata=dict(demo.metadata),
                )
            )
        tr = TransformRecord(
            name="swap_answers",
            params={"seed": seed},
            details={"swaps": answer_log, "changed": any(x["before"] != x["after"] for x in answer_log)},
        )
        return _rebuild_episode(episode, new_demos, tr, variant_suffix="swap_answers")

    new_demos = []
    dropped_count = 0
    for demo in demos:
        kept_parts = tuple(p for p in demo.parts if p.type != "image")
        dropped_count += len(demo.parts) - len(kept_parts)
        if not kept_parts:
            kept_parts = (ContentPart.from_text(""),)
        new_demos.append(
            DemoRecord(
                id=demo.id,
                parts=kept_parts,
                answer=demo.answer,
                source=demo.source,
                split=demo.split,
                subset=demo.subset,
                group_id=demo.group_id,
                task_type=demo.task_type,
                choices=dict(demo.choices),
                metadata=dict(demo.metadata),
            )
        )
    tr = TransformRecord(
        name="drop_demo_images",
        params={},
        details={"dropped_image_parts": dropped_count},
    )
    return _rebuild_episode(episode, new_demos, tr, variant_suffix="drop_demo_images")


def build_diagnostic_plan(
    baseline_plan: EpisodePlan,
    perturbation: str,
    *,
    seed: int = 42,
    fallback_bank_demos: Sequence[DemoRecord] = (),
) -> EpisodePlan:
    """Exclude all evaluation queries from the pool of replacement examples."""
    donors = DemoBankView(fallback_bank_demos, bank_version=baseline_plan.bank_ref.version)
    if donors and perturbation in ("swap_images", "swap_answers"):
        blocked = donors.resources.excluded_ids(ep.query for ep in baseline_plan.episodes)
        donors = donors.filter(exclude_ids=list(blocked))
    variants = tuple(
        apply_perturbation(ep, perturbation, seed=seed, fallback_bank_demos=donors)
        for ep in baseline_plan.episodes
    )
    return EpisodePlan(
        plan_id=f"{baseline_plan.plan_id}__{perturbation}",
        bank_ref=baseline_plan.bank_ref,
        episodes=variants,
        version=baseline_plan.version + 1,
        parent_plan_id=baseline_plan.plan_id,
        metadata={
            **baseline_plan.metadata,
            "diagnostic_perturbation": perturbation,
            "parent_plan_id": baseline_plan.plan_id,
        },
    )


def compare_paired_reports(
    baseline: EvalReport,
    variant: EvalReport,
    *,
    variant_name: str,
) -> dict[str, Any]:
    """Compare baseline and variant scores by query ID."""
    base_by_q = {r.query_id: r for r in baseline.per_item}
    var_by_q = {r.query_id: r for r in variant.per_item}
    common_qids = [r.query_id for r in baseline.per_item if r.query_id in var_by_q]

    both_correct = 0
    baseline_only = 0
    variant_only = 0
    both_wrong = 0
    per_query: list[dict[str, Any]] = []

    for qid in common_qids:
        b = base_by_q[qid]
        v = var_by_q[qid]
        if b.correct and v.correct:
            outcome = "both_correct"
            both_correct += 1
        elif b.correct and not v.correct:
            outcome = "baseline_only"
            baseline_only += 1
        elif not b.correct and v.correct:
            outcome = "variant_only"
            variant_only += 1
        else:
            outcome = "both_wrong"
            both_wrong += 1
        per_query.append(
            {
                "query_id": qid,
                "baseline_episode_id": b.episode_id,
                "variant_episode_id": v.episode_id,
                "baseline_prediction": b.prediction,
                "variant_prediction": v.prediction,
                "reference": b.reference,
                "baseline_score": b.score,
                "variant_score": v.score,
                "score_delta": round(v.score - b.score, 6),
                "outcome": outcome,
            }
        )

    n = len(common_qids)
    base_acc = (sum(1 for qid in common_qids if base_by_q[qid].correct) / n) if n else 0.0
    var_acc = (sum(1 for qid in common_qids if var_by_q[qid].correct) / n) if n else 0.0
    base_mean = (sum(base_by_q[qid].score for qid in common_qids) / n) if n else 0.0
    var_mean = (sum(var_by_q[qid].score for qid in common_qids) / n) if n else 0.0

    return {
        "variant_name": variant_name,
        "paired_count": n,
        "baseline_accuracy": round(base_acc, 6),
        "variant_accuracy": round(var_acc, 6),
        "accuracy_delta": round(var_acc - base_acc, 6),
        "baseline_mean_score": round(base_mean, 6),
        "variant_mean_score": round(var_mean, 6),
        "mean_score_delta": round(var_mean - base_mean, 6),
        "contingency": {
            "both_correct": both_correct,
            "baseline_only": baseline_only,
            "variant_only": variant_only,
            "both_wrong": both_wrong,
        },
        "per_query": per_query,
    }
