"""Paired input interventions on a frozen demonstration plan."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core.exceptions import ConfigError
from ..core.io import write_json
from ..core.protocols import ModelBackend, Scorer
from ..core.types import Episode, EpisodePlan, ReferenceLabel, TransformRecord
from ..evaluation.requests import validate_episodes
from ..prompts.renderer import PromptRenderer
from .perturbations import _rebuild_episode

if TYPE_CHECKING:
    from ..services.session import Session

POSITION_PROBES = ("leave_one_out", "remove_image", "remove_text")
DEFAULT_PROBES = (*POSITION_PROBES, "reverse_order", "swap_images", "swap_answers")
PROBES = (*DEFAULT_PROBES, "zero_shot")


def _intervene(
    ep: Episode, probe: str, position: int | None, renderer: PromptRenderer
) -> Episode | None:
    demos = list(ep.demos)
    params: dict[str, Any] = {}
    key = probe
    if position is not None:
        if position > len(demos):
            return None
        i = position - 1
        demo = demos[i]
        key = f"{probe}_{position}"
        params = {"position": position, "demo_id": demo.id}
        if probe == "leave_one_out":
            del demos[i]
        else:
            modality = probe.removeprefix("remove_")
            kept = tuple(p for p in demo.parts if p.type != modality)
            # Avoid creating an empty user message in a chat prompt.
            if kept == demo.parts or not any(
                p.type == "image" or (p.text or "").strip() for p in kept
            ):
                return None
            demos[i] = replace(demo, parts=kept, choices={} if modality == "text" else demo.choices)
    elif probe == "zero_shot":
        demos = []
    elif probe == "reverse_order":
        demos.reverse()
    elif probe == "swap_answers":
        for i, donor in enumerate(ep.demos[1:] + ep.demos[:1]):
            demos[i] = replace(demos[i], answer=donor.answer)
    elif probe == "swap_images":
        # Rotate image slots without introducing donors, new images or different counts.
        images = [p for d in demos for p in d.parts if p.type == "image"]
        counts = [len(d.image_paths) for d in demos if d.has_images]
        if len(counts) < 2 or len(set(counts)) > 1:
            return None
        offset = counts[0]
        donors = iter(images[offset:] + images[:offset])
        for i, demo in enumerate(demos):
            parts = tuple(next(donors) if p.type == "image" else p for p in demo.parts)
            demos[i] = replace(demo, parts=parts)
    else:
        raise ConfigError(f"Unknown probe {probe!r}.")
    if tuple(demos) == ep.demos:
        return None
    variant = _rebuild_episode(
        ep, demos, TransformRecord(name=probe, params=params), variant_suffix=key, renderer=renderer
    )
    return variant if variant.request_fingerprint != ep.request_fingerprint else None


def _groups(
    plan: EpisodePlan, probes: Sequence[str], renderer: PromptRenderer
) -> Iterator[tuple[str, int | None, EpisodePlan]]:
    width = max(len(ep.demos) for ep in plan.episodes)
    for probe in probes:
        positions = range(1, width + 1) if probe in POSITION_PROBES else (None,)
        for position in positions:
            key = f"{probe}_{position}" if position else probe
            variants = tuple(
                variant
                for ep in plan.episodes
                if (variant := _intervene(ep, probe, position, renderer)) is not None
            )
            yield probe, position, replace(
                plan,
                plan_id=f"{plan.plan_id}__{key}",
                episodes=variants,
                version=plan.version + 1,
                parent_plan_id=plan.plan_id,
                metadata={**plan.metadata, "intervention": key},
            )


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(r["status"] for r in rows)
    drops = [r["score_drop"] for r in rows if r["score_drop"] is not None]
    flips = [r["prediction_changed"] for r in rows if r["prediction_changed"] is not None]
    return {
        "paired": len(flips),
        "scored": len(drops),
        "unchanged_input": counts["unchanged_input"],
        "failed": counts["baseline_failed"] + counts["variant_failed"],
        "flip_rate": _mean(flips),
        "mean_score_drop": _mean(drops),
    }


def explain_plan(
    session: Session,
    plan: EpisodePlan,
    *,
    labels: dict[str, ReferenceLabel] | None = None,
    probes: Sequence[str] = DEFAULT_PROBES,
    backend: ModelBackend | None = None,
    scorer: Scorer | None = None,
    output_dir: str | Path | None = None,
    max_requests: int | None = None,
    dry_run: bool = False,
    retry_uncertain: bool = False,
    thumbnails: bool = False,
) -> dict[str, Any]:
    """Measure score loss and prediction changes on matched, successful requests."""
    validate_episodes(plan.episodes)
    if not plan.episodes:
        raise ConfigError("An explanation requires at least one query.")
    if max_requests is not None and (type(max_requests) is not int or max_requests < 0):
        raise ConfigError("max_requests must be a non-negative integer.")
    if not probes or len(set(probes)) != len(probes) or set(probes) - set(PROBES):
        raise ConfigError(f"Choose distinct probes from {PROBES}.")
    model = backend or session.backend
    judge = scorer or session.scorer
    root = Path(output_dir).resolve() if output_dir is not None else None
    report = {
        "plan_id": plan.plan_id,
        "model": getattr(model, "model_name", "unknown"),
        "backend": getattr(model, "name", type(model).__name__),
        "scorer": getattr(judge, "name", type(judge).__name__) if labels else None,
        "dry_run": dry_run,
        "queries": len(plan.episodes),
        "probes": list(probes),
    }
    if dry_run or max_requests is not None:
        budget = len(plan.episodes)
        for _, _, variant in _groups(plan, probes, session.renderer):
            budget += len(variant.episodes)
        report["planned_requests"] = budget
        if max_requests is not None and budget > max_requests:
            raise ConfigError(
                f"Plan requires up to {budget} requests, above max_requests={max_requests}."
            )
        if dry_run:
            return report

    def execute(batch: EpisodePlan, key: str) -> tuple[dict, dict]:
        if not batch.episodes:
            return {}, {}
        batch_labels = {
            ep.query.id: labels[ep.query.id]
            for ep in batch.episodes
            if labels and ep.query.id in labels
        }
        result = session.evaluate(
            batch,
            labels=batch_labels,
            backend=model,
            scorer=judge,
            run_dir=root / key if root else None,
            retry_uncertain=retry_uncertain,
            reuse_saved_labels=False,
        )
        preds = {p.query_id: p for p in result["predictions"]}
        scores = (
            {s.query_id: s.score for s in result["report"].per_item} if result["report"] else {}
        )
        return preds, scores

    baseline, base_scores = execute(plan, "baseline")
    valid = {
        qid for qid, pred in baseline.items() if pred.status == "ok" and pred.prediction.strip()
    }
    report.update(
        baseline_ok=len(valid),
        baseline_mean_score=_mean(list(base_scores.values())),
        baseline_scored=len(base_scores),
        interventions=[],
    )
    planned = len(plan.episodes)
    for probe, position, variant in _groups(plan, probes, session.renderer):
        key = variant.metadata["intervention"]
        changed = {ep.query.id for ep in variant.episodes}
        planned += len(changed)
        batch = replace(
            variant, episodes=tuple(ep for ep in variant.episodes if ep.query.id in valid)
        )
        preds, scores = execute(batch, key)
        rows = []
        for ep in plan.episodes:
            qid = ep.query.id
            before, after = baseline.get(qid), preds.get(qid)
            if qid not in changed:
                status = "unchanged_input"
            elif qid not in valid:
                status = "baseline_failed"
            elif not after or after.status != "ok" or not after.prediction.strip():
                status = "variant_failed"
            else:
                status = "paired"
            paired = status == "paired"
            rows.append(
                {
                    "query_id": qid,
                    "status": status,
                    "demo_id": (
                        ep.demos[position - 1].id
                        if position and position <= len(ep.demos)
                        else None
                    ),
                    "baseline_status": before.status if before else "missing",
                    "variant_status": after.status if after else "not_sent",
                    "baseline_prediction": before.prediction if qid in valid else None,
                    "variant_prediction": after.prediction if paired else None,
                    "baseline_score": base_scores.get(qid),
                    "variant_score": scores.get(qid),
                    "prediction_changed": (
                        before.prediction.strip() != after.prediction.strip() if paired else None
                    ),
                    "score_drop": (
                        round(base_scores[qid] - scores[qid], 6)
                        if paired and qid in scores and qid in base_scores
                        else None
                    ),
                }
            )
        report["interventions"].append(
            {
                "key": key,
                "probe": probe,
                "position": position,
                **_summary(rows),
                "rows": rows,
            }
        )
    report["planned_requests"] = planned
    if root:
        from ..ui.explanation import write_explanation_html

        write_json(root / "explanation.json", report)
        write_explanation_html(root / "explanation.html", report, plan, thumbnails=thumbnails)
    return report
