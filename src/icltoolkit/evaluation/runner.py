from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..core.exceptions import StalePredictionError
from ..core.io import ensure_dir, read_jsonl, write_json, write_jsonl
from ..core.protocols import ModelBackend, Scorer
from ..core.types import (
    Episode,
    EpisodePlan,
    EvalReport,
    PredictionRecord,
    ReferenceLabel,
    RenderedRequest,
    ScoreRecord,
)
from ..prompts.renderer import PromptRenderer, TraceMode
from .requests import execute_requests, validate_episodes


def load_predictions(path: str | Path) -> list[PredictionRecord]:
    p = Path(path)
    if not p.exists():
        return []
    return [PredictionRecord.from_dict(row) for row in read_jsonl(p)]


def save_predictions(path: str | Path, predictions: Sequence[PredictionRecord]) -> Path:
    return write_jsonl(path, (p.to_dict() for p in predictions))


def audit_predictions(
    episodes: Sequence[Episode],
    predictions: Sequence[PredictionRecord],
) -> dict[str, Any]:
    """Identify incomplete, ambiguous, or stale predictions."""
    validate_episodes(episodes)
    expected_by_ep = {ep.episode_id: ep for ep in episodes}
    counts = Counter(p.episode_id for p in predictions)
    duplicate_ids = sorted(ep_id for ep_id, cnt in counts.items() if cnt > 1)

    unexpected = sorted(set(counts) - set(expected_by_ep))
    latest_by_ep: dict[str, PredictionRecord] = {}
    stale_ids: list[str] = []
    for p in predictions:
        ep = expected_by_ep.get(p.episode_id)
        if ep is None or counts[p.episode_id] > 1:
            continue
        if not p.matches_episode(ep):
            stale_ids.append(p.episode_id)
            continue
        latest_by_ep[p.episode_id] = p

    missing_ids: list[str] = []
    failed_ids: list[str] = []
    uncertain_ids: list[str] = []
    ok_ids: list[str] = []

    for ep in episodes:
        rec = latest_by_ep.get(ep.episode_id)
        if rec is None:
            missing_ids.append(ep.episode_id)
        elif rec.status == "ok" and rec.prediction.strip():
            ok_ids.append(ep.episode_id)
        elif rec.status == "uncertain_timeout":
            uncertain_ids.append(ep.episode_id)
        else:
            failed_ids.append(ep.episode_id)

    return {
        "valid_map": latest_by_ep,
        "unexpected_ids": unexpected,
        "complete": len(ok_ids) == len(episodes) and not unexpected,
        "ok_ids": ok_ids,
        "missing_ids": missing_ids,
        "duplicate_ids": duplicate_ids,
        "failed_ids": failed_ids,
        "uncertain_ids": uncertain_ids,
        "stale_ids": sorted(set(stale_ids)),
    }


def score_predictions(
    *,
    run_id: str,
    episodes: Sequence[Episode],
    predictions: Sequence[PredictionRecord],
    labels: dict[str, ReferenceLabel],
    scorer: Scorer,
    strict_fingerprint: bool = True,
) -> EvalReport:
    """Align predictions by episode and query ID before scoring."""
    expected_by_ep = {ep.episode_id: ep for ep in episodes}
    if strict_fingerprint:
        for pred in predictions:
            ep = expected_by_ep.get(pred.episode_id)
            if ep is not None and not pred.matches_episode(ep):
                raise StalePredictionError(
                    f"Prediction for episode {pred.episode_id!r} belongs to fingerprint "
                    f"{pred.episode_fingerprint!r}, but current episode is {ep.episode_fingerprint!r}."
                )

    audit = audit_predictions(episodes, predictions)
    if audit["unexpected_ids"] or audit["duplicate_ids"]:
        raise StalePredictionError("Duplicate or unexpected prediction IDs. Refusing to score.")
    if any(k != ref.query_id for k, ref in labels.items()):
        raise StalePredictionError("Reference label IDs do not match their keys.")
    valid_map: dict[str, PredictionRecord] = audit["valid_map"]

    if (
        hasattr(scorer, "is_available")
        and callable(scorer.is_available)
        and not scorer.is_available()
    ):
        return EvalReport(
            run_id=run_id,
            scorer_name=getattr(scorer, "name", scorer.__class__.__name__),
            total=len(episodes),
            scored=0,
            correct=0,
            accuracy=0.0,
            mean_score=0.0,
            missing_ids=tuple(audit["missing_ids"]),
            duplicate_ids=tuple(audit["duplicate_ids"]),
            failed_ids=tuple(audit["failed_ids"]),
            uncertain_ids=tuple(audit["uncertain_ids"]),
            per_item=(),
            metrics={"predictions_preserved": True},
            judge_status="unavailable",
        )

    score_records: list[ScoreRecord] = []
    for ep in episodes:
        pred = valid_map.get(ep.episode_id)
        ref = labels.get(ep.query.id)
        if pred is None or pred.status != "ok" or not pred.prediction.strip() or ref is None:
            continue
        score_records.append(scorer.score_one(ep, pred, ref))

    scored = len(score_records)
    correct = sum(1 for r in score_records if r.correct)
    accuracy = (correct / scored) if scored > 0 else 0.0
    mean_score = (sum(r.score for r in score_records) / scored) if scored > 0 else 0.0

    return EvalReport(
        run_id=run_id,
        scorer_name=getattr(scorer, "name", scorer.__class__.__name__),
        total=len(episodes),
        scored=scored,
        correct=correct,
        accuracy=round(accuracy, 6),
        mean_score=round(mean_score, 6),
        missing_ids=tuple(audit["missing_ids"]),
        duplicate_ids=tuple(audit["duplicate_ids"]),
        failed_ids=tuple(audit["failed_ids"]),
        uncertain_ids=tuple(audit["uncertain_ids"]),
        per_item=tuple(score_records),
        metrics={
            "accuracy": round(accuracy, 6),
            "mean_score": round(mean_score, 6),
            "coverage": scored / len(episodes) if episodes else 0.0,
            "missing_label_ids": [ep.query.id for ep in episodes if ep.query.id not in labels],
        },
        judge_status="ok" if scored and scored == len(episodes) else "partial",
    )


class EvaluationRunner:
    """Render a plan and execute only requests that need inference."""

    def __init__(self, *, renderer: PromptRenderer | None = None) -> None:
        self.renderer = renderer or PromptRenderer()

    def execute(
        self,
        plan: EpisodePlan,
        backend: ModelBackend,
        *,
        run_dir: str | Path | None = None,
        trace_mode: TraceMode = "off",
        trace_sample_rate: int = 10,
        resume: bool = True,
        retry_failed: bool = True,
        retry_uncertain: bool = False,
        dry_run: bool = False,
        persist_results: bool = True,
    ) -> list[PredictionRecord]:
        validate_episodes(plan.episodes)
        out_dir = ensure_dir(run_dir) if run_dir is not None else None
        pred_file = out_dir / "predictions.jsonl" if out_dir else None

        pending: list[tuple[Episode, RenderedRequest]] = []
        rendered_preview: list[dict[str, Any]] = []
        for idx, ep in enumerate(plan.episodes):
            rendered = self.renderer.render(
                ep.query,
                ep.demos,
                ep.prompt_config,
                trace_mode=trace_mode,
                sample_index=idx,
                trace_sample_rate=trace_sample_rate,
            )
            if dry_run:
                rendered_preview.append(
                    {
                        "episode_id": ep.episode_id,
                        "query_id": ep.query.id,
                        "request_fingerprint": rendered.request_fingerprint,
                        "format": rendered.format,
                        "image_order": list(rendered.image_order),
                        "num_messages": len(rendered.messages),
                    }
                )
            else:
                pending.append((ep, rendered))

        if dry_run:
            if run_dir is not None:
                write_json(Path(run_dir) / "dry_run_preview.json", rendered_preview)
            return []

        ordered = execute_requests(
            pending,
            backend,
            previous=load_predictions(pred_file) if pred_file else (),
            checkpoint_dir=out_dir / ".requests" if out_dir else None,
            resume=resume,
            retry_failed=retry_failed,
            retry_uncertain=retry_uncertain,
        )
        if persist_results and out_dir and pred_file:
            write_json(out_dir / "plan.json", plan.to_dict())
            save_predictions(pred_file, ordered)
        return ordered
