from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..core.exceptions import ConfigError
from ..core.io import read_json, read_jsonl, resolve_data_path
from ..core.isolation import ResourceIndex
from ..core.registry import default_registry
from ..core.types import BankSourceSpec, ContentPart, Sample


def _resolve_sample_media_paths(sample: Sample, *, base_dir: Path | None) -> Sample:
    if not sample.has_images:
        return sample
    new_parts: list[ContentPart] = []
    changed = False
    for part in sample.parts:
        if part.type == "image" and part.image_path:
            raw = part.image_path
            if raw.startswith(("http://", "https://", "data:")):
                new_parts.append(part)
            else:
                resolved = str(resolve_data_path(raw, base_dir=base_dir))
                if resolved != raw:
                    changed = True
                new_parts.append(
                    ContentPart.from_image(
                        resolved,
                        image_id=part.image_id,
                        mime_type=part.mime_type,
                    )
                )
        else:
            new_parts.append(part)
    if not changed:
        return sample
    return Sample(
        id=sample.id,
        parts=tuple(new_parts),
        answer=sample.answer,
        acceptable_answers=sample.acceptable_answers,
        source=sample.source,
        split=sample.split,
        subset=sample.subset,
        group_id=sample.group_id,
        task_type=sample.task_type,
        choices=dict(sample.choices),
        metadata=dict(sample.metadata),
    )


def _filter_samples(
    samples: Sequence[Sample],
    *,
    split: str | None = None,
    subset: str | None = None,
    ids: Sequence[str] | None = None,
) -> list[Sample]:
    id_set = set(str(x) for x in ids) if ids is not None else None
    out: list[Sample] = []
    for s in samples:
        if split is not None and s.split != split:
            continue
        if subset is not None and s.subset != subset:
            continue
        if id_set is not None and s.id not in id_set:
            continue
        out.append(s)
    return out


class JsonlDataSource:
    """Load samples from JSON Lines or a JSON array."""

    def __init__(self, path: str | Path, *, name: str | None = None, base_dir: Path | None = None) -> None:
        self.path = resolve_data_path(str(path), base_dir=base_dir)
        self.name = name or self.path.stem

    def load(
        self,
        *,
        split: str | None = None,
        subset: str | None = None,
        ids: Sequence[str] | None = None,
    ) -> list[Sample]:
        if not self.path.exists():
            raise FileNotFoundError(f"Data source file not found: {self.path}")
        if self.path.suffix.lower() == ".json":
            raw = read_json(self.path)
            rows = raw if isinstance(raw, list) else raw.get("records", raw.get("data", []))
        else:
            rows = read_jsonl(self.path)
        samples: list[Sample] = []
        for row in rows:
            rec = dict(row)
            rec.setdefault("source", self.name)
            sample = Sample.from_dict(rec)
            sample = _resolve_sample_media_paths(sample, base_dir=self.path.parent)
            samples.append(sample)
        return _filter_samples(samples, split=split, subset=subset, ids=ids)


class InMemoryDataSource:
    """Load samples from objects or dictionaries."""

    def __init__(self, samples: Sequence[Sample | dict[str, Any]], *, name: str = "memory") -> None:
        self.name = name
        self._samples = [
            s if isinstance(s, Sample) else Sample.from_dict({"source": name, **s})
            for s in samples
        ]

    def load(
        self,
        *,
        split: str | None = None,
        subset: str | None = None,
        ids: Sequence[str] | None = None,
    ) -> list[Sample]:
        return _filter_samples(self._samples, split=split, subset=subset, ids=ids)


def load_samples_from_source_spec(
    spec: BankSourceSpec,
    *,
    base_dir: Path | None = None,
) -> list[Sample]:
    """Apply source metadata and filters to loaded samples."""
    if spec.samples is not None:
        source = InMemoryDataSource(spec.samples, name=spec.name)
    elif spec.source_type in ("jsonl", "json"):
        if not spec.path:
            raise ConfigError(f"Source {spec.name!r} of type {spec.source_type!r} requires `path`.")
        source = JsonlDataSource(spec.path, name=spec.name, base_dir=base_dir)
    elif default_registry.has("source", spec.source_type):
        source = default_registry.create(
            "source",
            spec.source_type,
            name=spec.name,
            path=spec.path,
            base_dir=base_dir,
            **spec.options,
        )
    else:
        raise ConfigError(f"Unsupported source_type: {spec.source_type!r} for source {spec.name!r}")

    loaded = source.load(split=spec.split, subset=spec.subset, ids=spec.ids)
    stamped: list[Sample] = []
    for s in loaded:
        stamped.append(
            Sample(
                id=s.id,
                parts=s.parts,
                answer=s.answer,
                acceptable_answers=s.acceptable_answers,
                source=spec.name,
                split=s.split,
                subset=s.subset,
                group_id=s.group_id,
                task_type=s.task_type,
                choices=dict(s.choices),
                metadata=dict(s.metadata),
            )
        )
    return stamped


def group_isolated_split(
    samples: Sequence[Sample],
    *,
    ratios: dict[str, float],
    seed: int = 42,
) -> dict[str, list[Sample]]:
    """Keep records connected by shared media or documents in the same split."""
    if not ratios or any(v <= 0 for v in ratios.values()):
        raise ValueError("ratios must be a non-empty mapping of positive weights.")
    total_w = sum(ratios.values())
    norm_ratios = {k: v / total_w for k, v in ratios.items()}

    groups: dict[str, list[Sample]] = {}
    components = ResourceIndex(samples).components()
    for s in samples:
        groups.setdefault(components[s.id], []).append(s)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    # Pack large groups first and use the seed to break ties.
    shuffled_rank = {g: idx for idx, g in enumerate(group_keys)}
    ordered_groups = sorted(group_keys, key=lambda g: (-len(groups[g]), shuffled_rank[g]))

    total_items = len(samples)
    targets = {name: norm_ratios[name] * total_items for name in ratios}
    buckets: dict[str, list[Sample]] = {name: [] for name in ratios}
    bucket_names = list(ratios.keys())

    for gid in ordered_groups:
        best_bucket = max(
            bucket_names,
            key=lambda b: (targets[b] - len(buckets[b]), -bucket_names.index(b)),
        )
        buckets[best_bucket].extend(groups[gid])

    for name in buckets:
        buckets[name].sort(key=lambda s: s.id)
    return buckets


default_registry.register("source", "jsonl", JsonlDataSource)
default_registry.register("source", "json", JsonlDataSource)
default_registry.register("source", "memory", InMemoryDataSource)
