"""Interfaces for user-provided components."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np

    from .types import (
        BackendCapabilities,
        DemoRecord,
        Episode,
        PredictionRecord,
        Query,
        ReferenceLabel,
        RenderedRequest,
        Sample,
        ScoreRecord,
        SelectionResult,
    )


@runtime_checkable
class DataSource(Protocol):
    """Load samples from a dataset."""

    name: str

    def load(
        self,
        *,
        split: str | None = None,
        subset: str | None = None,
        ids: Sequence[str] | None = None,
    ) -> list[Sample]: ...


@runtime_checkable
class BankView(Protocol):
    """Read-only candidates available to a selector."""

    @property
    def bank_version(self) -> str: ...

    def __len__(self) -> int: ...

    def __iter__(self) -> Any: ...

    def ids(self) -> list[str]: ...

    def get(self, demo_id: str) -> DemoRecord: ...

    def all(self) -> list[DemoRecord]: ...

    def filter(
        self,
        *,
        exclude_ids: Sequence[str] = (),
        exclude_group_ids: Sequence[str] = (),
        sources: Sequence[str] | None = None,
        splits: Sequence[str] | None = None,
        subsets: Sequence[str] | None = None,
        predicate: Any = None,
    ) -> BankView: ...


@runtime_checkable
class TextEncoder(Protocol):
    """Map text to embedding vectors."""

    @property
    def name(self) -> str: ...

    @property
    def fingerprint(self) -> str: ...

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray: ...


@runtime_checkable
class ImageEncoder(Protocol):
    """Map images to embedding vectors."""

    @property
    def name(self) -> str: ...

    @property
    def fingerprint(self) -> str: ...

    def encode_images(self, image_paths: Sequence[str]) -> np.ndarray: ...


@runtime_checkable
class Selector(Protocol):
    """Return ordered demo IDs or a SelectionResult for a filtered bank."""

    name: str

    def select(
        self,
        query: Query,
        bank_view: BankView,
        *,
        k: int,
        seed: int | None = None,
    ) -> Sequence[str] | SelectionResult: ...


@runtime_checkable
class ModelBackend(Protocol):
    """Generate predictions for rendered episodes."""

    name: str
    model_name: str
    capabilities: BackendCapabilities

    def generate(
        self,
        episode: Episode,
        rendered: RenderedRequest,
    ) -> PredictionRecord: ...


@runtime_checkable
class Scorer(Protocol):
    """Score a prediction against its reference label."""

    name: str

    def score_one(
        self,
        episode: Episode,
        prediction: PredictionRecord,
        reference: ReferenceLabel,
    ) -> ScoreRecord: ...


@runtime_checkable
class DataExporter(Protocol):
    """Write training records in a target format."""

    name: str

    def export(
        self,
        records: Sequence[dict[str, Any]],
        output_path: str,
        *,
        supervision: str = "query_only",
        prompt_format: str = "single_turn_interleaved",
    ) -> dict[str, Any]: ...
