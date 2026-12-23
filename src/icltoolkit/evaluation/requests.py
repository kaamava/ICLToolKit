"""Shared request validation and recovery for both evaluation paths."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..backends.openai_compat import OpenAICompatBackend
from ..core.exceptions import BackendExecutionError, ConfigError, StalePredictionError
from ..core.inference import backend_fingerprint, inference_fingerprint
from ..core.io import read_json, write_json
from ..core.types import Episode, PredictionRecord, RenderedRequest


def validate_episodes(episodes: Sequence[Episode]) -> None:
    for label, ids in (
        ("episode", [ep.episode_id for ep in episodes]),
        ("query", [ep.query.id for ep in episodes]),
    ):
        if any(not key.strip() for key in ids) or len(set(ids)) != len(ids):
            raise ConfigError(f"Every {label} ID must be nonempty and unique.")


def _failure(backend: Any, ep: Episode, error: BackendExecutionError) -> PredictionRecord:
    return PredictionRecord(
        episode_id=ep.episode_id,
        query_id=ep.query.id,
        episode_fingerprint=ep.episode_fingerprint,
        request_fingerprint=ep.request_fingerprint,
        backend_name=getattr(backend, "name", type(backend).__name__),
        model_name=getattr(backend, "model_name", "unknown"),
        prediction="",
        status="uncertain_timeout" if error.state_unknown else "failed",
        error=str(error),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def execute_requests(
    items: list[tuple[Episode, RenderedRequest]],
    backend: Any,
    *,
    checkpoint_dir: Path | None,
    previous: Sequence[PredictionRecord] = (),
    resume: bool = True,
    retry_failed: bool = True,
    retry_uncertain: bool = False,
) -> list[PredictionRecord]:
    """Checkpoint each API call before dispatch and again after its response."""
    validate_episodes([ep for ep, _ in items])
    backend_key = backend_fingerprint(backend)
    keys = {ep.episode_id: inference_fingerprint(backend_key, ep, req) for ep, req in items}
    prior = {p.episode_id: p for p in previous}
    if len(prior) != len(previous):
        raise StalePredictionError("Duplicate episode IDs in saved predictions.")
    paths = {}
    if checkpoint_dir is not None and isinstance(backend, OpenAICompatBackend):
        paths = {eid: checkpoint_dir / f"{key}.json" for eid, key in keys.items()}

    results: dict[str, PredictionRecord] = {}
    pending = []
    for ep, req in items:
        eid = ep.episode_id
        if req.request_fingerprint != ep.request_fingerprint:
            raise StalePredictionError(f"Rendered content changed for {eid!r}. Rebuild the plan.")
        old = prior.get(eid)
        if eid in paths and paths[eid].exists():
            old = PredictionRecord.from_dict(read_json(paths[eid]))
            if old.inference_fingerprint != keys[eid] or not old.matches_episode(ep):
                raise StalePredictionError(f"Invalid request checkpoint for {eid!r}.")
        if old and old.matches_episode(ep):
            if old.inference_fingerprint == keys[eid] and (
                old.model_name != getattr(backend, "model_name", old.model_name)
                or old.backend_name != getattr(backend, "name", old.backend_name)
            ):
                raise StalePredictionError(f"Wrong cached model or backend for {eid!r}.")
            if (
                old.status == "uncertain_timeout"
                and not old.inference_fingerprint
                and not retry_uncertain
            ):
                raise StalePredictionError(
                    "Legacy uncertain request. Verify it before using retry_uncertain."
                )
            if old.inference_fingerprint == keys[eid]:
                hold = old.status == "uncertain_timeout" and not retry_uncertain
                if hold or (
                    resume and (old.status == "ok" or (old.status == "failed" and not retry_failed))
                ):
                    results[eid] = old
                    continue
        pending.append((ep, req))

    expected = {ep.episode_id: ep for ep, _ in pending}

    def checked(record: PredictionRecord) -> PredictionRecord:
        eid = record.episode_id
        ep = expected.get(eid)
        if ep is None or not record.matches_episode(ep):
            raise StalePredictionError(f"Unexpected or mismatched response for {eid!r}.")
        if record.inference_fingerprint and record.inference_fingerprint != keys[eid]:
            raise StalePredictionError(f"Wrong inference identity for {eid!r}.")
        if record.model_name != getattr(
            backend, "model_name", record.model_name
        ) or record.backend_name != getattr(backend, "name", record.backend_name):
            raise StalePredictionError(f"Wrong model for {eid!r}.")
        if record.status == "ok" and not record.prediction.strip():
            record = replace(record, status="failed", error="Empty response")
        return replace(record, inference_fingerprint=keys[eid])

    def checkpoint(record: PredictionRecord) -> None:
        verified = checked(record)
        write_json(paths[verified.episode_id], verified.to_dict())

    def before_send(ep: Episode) -> None:
        checkpoint(
            _failure(
                backend,
                ep,
                BackendExecutionError(
                    "Dispatched without a confirmed response. Verify before retrying.",
                    state_unknown=True,
                ),
            )
        )

    if pending:
        if paths:
            batch = backend.generate_batch(pending, before_send=before_send, on_result=checkpoint)
        elif callable(getattr(backend, "generate_batch", None)):
            batch = backend.generate_batch(pending)
        else:
            batch = []
            for ep, rendered in pending:
                try:
                    batch.append(backend.generate(ep, rendered))
                except BackendExecutionError as error:
                    batch.append(_failure(backend, ep, error))
        for record in batch:
            eid = record.episode_id
            if eid in results:
                raise StalePredictionError(f"Duplicate response for {eid!r}.")
            results[eid] = checked(record)
        missing = expected.keys() - results.keys()
        if missing:
            raise StalePredictionError(f"Missing backend responses for {sorted(missing)[:5]}.")
    return [results[ep.episode_id] for ep, _ in items]
