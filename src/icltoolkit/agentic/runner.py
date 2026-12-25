"""Run an adaptive policy and publish its final contexts as a regular plan."""

from __future__ import annotations

from pathlib import Path

from ..core.exceptions import ConfigError
from ..core.fingerprint import fingerprint
from ..core.io import ensure_dir, read_json
from ..core.types import EpisodePlan
from ..evaluation.scorers import LLMJudgeScorer
from ..services.session import split_queries_and_labels


def evaluate(
    env,
    queries,
    *,
    labels=None,
    run_dir=None,
    dry_run=False,
    max_requests=None,
    retry_uncertain=False,
):
    inputs, references = split_queries_and_labels(queries)
    if not inputs:
        raise ConfigError("Agent evaluation requires at least one query.")
    references.update(labels or {})
    if any(key != ref.query_id for key, ref in references.items()) or references.keys() - {
        q.id for q in inputs
    }:
        raise ConfigError("Reference labels must match the evaluated query IDs.")
    session = env.session
    judge = session.scorer
    judge_limit = (
        len(references) if isinstance(judge, LLMJudgeScorer) and judge.is_available() else 0
    )
    limit = len(inputs) * env.max_model_calls + judge_limit
    if max_requests is not None and (type(max_requests) is not int or limit > max_requests):
        raise ConfigError(
            f"Maximum {limit} logical model calls exceeds max_requests={max_requests}."
        )
    if dry_run:
        return {
            "dry_run": True,
            "episode_count": len(inputs),
            "max_requests": limit,
            "max_steps": env.max_steps,
            "max_shots": env.max_shots,
            "max_model_calls": env.max_model_calls,
            "max_tokens": env.max_tokens,
            "retrievers": list(env.retrievers),
            "agent": type(env.agent).__name__,
        }
    out = ensure_dir(Path(run_dir).expanduser().resolve()) if run_dir is not None else None
    if out and (out / "run_manifest.json").exists():
        prior = read_json(out / "run_manifest.json")
        if "agentic" not in prior and prior.get("state") != "publishing":
            raise ConfigError("Choose a separate output directory for agentic runs.")

    episodes, predictions, trajectories = [], [], []
    for query in inputs:
        result = env.run(
            query,
            checkpoint_dir=out / ".requests" if out else None,
            retry_uncertain=retry_uncertain,
        )
        episodes.append(result.episode)
        if result.prediction is not None:
            predictions.append(result.prediction)
        trajectories.append(result.trajectory.to_dict())

    plan = EpisodePlan(
        plan_id=fingerprint([ep.episode_fingerprint for ep in episodes], prefix="plan_", length=16),
        bank_ref=session.bank.ref,
        episodes=tuple(episodes),
        metadata={
            "agent": type(env.agent).__name__,
            "seed": env.seed,
            "max_shots": env.max_shots,
            "max_steps": env.max_steps,
            "max_model_calls": env.max_model_calls,
            "max_tokens": env.max_tokens,
            "retrievers": list(env.retrievers),
            "candidate_pool_size": env.pool_size,
        },
    )
    result = session._finish_run(
        plan,
        predictions,
        references,
        session.backend,
        judge,
        out,
        trace_mode="summary",
        trajectories=trajectories,
    )
    return {**result, "trajectories": trajectories}
