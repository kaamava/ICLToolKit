"""Public values exchanged between the environment and its policies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ..core.types import DemoRecord, Episode, PredictionRecord, Query


@dataclass(frozen=True)
class Action:
    name: str
    demo_ids: tuple[str, ...] = ()

    def __post_init__(self):
        ids = self.demo_ids
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Expected an action name.")
        if (
            not isinstance(ids, (list, tuple))
            or any(not isinstance(i, str) or not i.strip() for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("demo_ids must be a sequence of unique, nonempty strings.")
        object.__setattr__(self, "demo_ids", tuple(ids))

    @classmethod
    def parse(cls, value: Action | str | dict) -> Action:
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(value)
        if not isinstance(value, dict) or "name" not in value or set(value) - {"name", "demo_ids"}:
            raise ValueError("Expected an action with name and optional demo_ids.")
        return cls(value["name"], value.get("demo_ids", ()))


@dataclass(frozen=True)
class Feedback:
    verdict: str
    issue: str = "none"

    def __post_init__(self):
        if self.verdict == "accept" and self.issue == "none":
            return
        if self.verdict == "retry" and self.issue in (
            "visual_mismatch",
            "insufficient_evidence",
            "invalid_format",
            "irrelevant_demos",
        ):
            return
        raise ValueError("Invalid feedback verdict or issue.")


@dataclass(frozen=True)
class Attempt:
    demo_ids: tuple[str, ...]
    prediction: str
    feedback: Feedback | None = None


@dataclass(frozen=True)
class Observation:
    query: Query
    candidates: tuple[DemoRecord, ...]
    selected: tuple[DemoRecord, ...]
    prediction: str | None
    feedback: Feedback | None
    attempts: tuple[Attempt, ...]
    candidate_scores: dict[str, float]
    actions: tuple[str, ...]
    available_actions: tuple[str, ...]
    max_shots: int
    remaining_steps: int
    remaining_calls: int
    remaining_tokens: int | None
    done: bool

    @property
    def demo_ids(self) -> tuple[str, ...]:
        return tuple(d.id for d in self.selected)


@dataclass(frozen=True)
class Trajectory:
    query_id: str
    seed: int
    steps: tuple[dict[str, Any], ...]
    calls: tuple[dict[str, Any], ...]
    termination: str
    truncated: bool
    episode_fingerprint: str

    def to_dict(self) -> dict:
        row = asdict(self)
        row["steps"] = list(row["steps"])
        row["calls"] = list(row["calls"])
        return row


@dataclass(frozen=True)
class AgenticResult:
    episode: Episode
    prediction: PredictionRecord | None
    trajectory: Trajectory
