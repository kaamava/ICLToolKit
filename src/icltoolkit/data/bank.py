from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cached_property
from urllib.parse import quote
from pathlib import Path
from typing import Any

from ..core.exceptions import BankBuildError
from ..core.fingerprint import fingerprint
from ..core.io import ensure_dir, read_json, read_jsonl, write_json, write_jsonl
from ..core.isolation import ResourceIndex
from ..core.types import BankRef, BankSourceSpec, BankSpec, DemoRecord, Sample
from .sources import load_samples_from_source_spec


def _deterministic_seed(base_seed: int, *tokens: object) -> int:
    payload = f"{base_seed}:" + ":".join(str(t) for t in tokens)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16], 16)


def _dedup_signature(record: DemoRecord, mode: str) -> str:
    if mode == "id":
        return record.id
    if mode == "input":
        return record.input_fingerprint()
    if mode == "content":
        return record.content_fingerprint()
    raise BankBuildError(f"Unsupported dedup_key: {mode!r}")


def _allocate_ratios(remaining: int, ratio_entries: list[tuple[int, float]]) -> dict[int, int]:
    """Use largest remainders to assign every remaining slot."""
    if remaining < 0:
        raise BankBuildError(f"Fixed allocations exceed total_size by {-remaining}.")
    if not ratio_entries:
        return {}
    total_weight = sum(w for _, w in ratio_entries)
    if total_weight <= 0:
        raise BankBuildError("Sum of ratio weights must be positive.")

    exact = [(idx, remaining * (w / total_weight)) for idx, w in ratio_entries]
    floors = {idx: int(math.floor(val)) for idx, val in exact}
    leftover = remaining - sum(floors.values())
    remainders = sorted(
        [(val - floors[idx], -idx, idx) for idx, val in exact],
        reverse=True,
    )
    for _, _, idx in remainders[:leftover]:
        floors[idx] += 1
    return floors


class DemoBankView:
    """Read-only view of eligible demonstrations."""

    def __init__(self, records: Sequence[DemoRecord], *, bank_version: str) -> None:
        self._records: tuple[DemoRecord, ...] = tuple(records)
        self._by_id: dict[str, DemoRecord] = {r.id: r for r in self._records}
        self._bank_version = bank_version

    @cached_property
    def resources(self) -> ResourceIndex:
        return ResourceIndex(self._records)

    @property
    def bank_version(self) -> str:
        return self._bank_version

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[DemoRecord]:
        return iter(self._records)

    def __contains__(self, demo_id: object) -> bool:
        return isinstance(demo_id, str) and demo_id in self._by_id

    def ids(self) -> list[str]:
        return [r.id for r in self._records]

    def get(self, demo_id: str) -> DemoRecord:
        if demo_id not in self._by_id:
            raise KeyError(f"Demo ID {demo_id!r} not found in BankView.")
        return self._by_id[demo_id]

    def all(self) -> list[DemoRecord]:
        return list(self._records)

    def sources(self) -> list[str]:
        seen: list[str] = []
        for r in self._records:
            if r.source not in seen:
                seen.append(r.source)
        return seen

    def filter(
        self,
        *,
        exclude_ids: Sequence[str] = (),
        exclude_group_ids: Sequence[str] = (),
        sources: Sequence[str] | None = None,
        splits: Sequence[str] | None = None,
        subsets: Sequence[str] | None = None,
        predicate: Callable[[DemoRecord], bool] | None = None,
    ) -> DemoBankView:
        ex_ids = set(str(x) for x in exclude_ids)
        ex_groups = set(str(x) for x in exclude_group_ids)
        if ex_groups:
            ex_ids.update(self.resources.excluded_ids(groups=ex_groups))
        src_set = set(sources) if sources is not None else None
        split_set = set(splits) if splits is not None else None
        subset_set = set(subsets) if subsets is not None else None

        filtered = [
            r
            for r in self._records
            if r.id not in ex_ids
            and r.metadata.get("source_local_id") not in ex_ids
            and (src_set is None or r.source in src_set)
            and (split_set is None or r.split in split_set)
            and (subset_set is None or r.subset in subset_set)
            and (predicate is None or predicate(r))
        ]
        view = DemoBankView(filtered, bank_version=self._bank_version)
        if "resources" in self.__dict__:
            view.resources = self.resources
        return view


class DemoBank:
    """A versioned collection of labeled demonstrations."""

    _MEMORY_STORE: dict[str, DemoBank] = {}

    def __init__(self, records: Sequence[DemoRecord], ref: BankRef, spec: BankSpec | None = None) -> None:
        self._records: tuple[DemoRecord, ...] = tuple(records)
        self._by_id: dict[str, DemoRecord] = {r.id: r for r in self._records}
        if len(self._by_id) != len(self._records):
            raise BankBuildError("Duplicate demo IDs. Assign globally unique IDs across sources.")
        self._view = DemoBankView(self._records, bank_version=ref.version)
        self.ref = ref
        self.spec = spec
        if len(self._records) == ref.size:
            DemoBank._MEMORY_STORE[ref.version] = self

    @property
    def version(self) -> str:
        return self.ref.version

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[DemoRecord]:
        return iter(self._records)

    def ids(self) -> list[str]:
        return [r.id for r in self._records]

    def get(self, demo_id: str) -> DemoRecord:
        return self._by_id[demo_id]

    def all(self) -> list[DemoRecord]:
        return list(self._records)

    def view(self) -> DemoBankView:
        return self._view

    @classmethod
    def from_records(
        cls,
        records: Sequence[DemoRecord | Sample | dict[str, Any]],
        *,
        name: str = "inline_bank",
        output_dir: str | Path | None = None,
    ) -> DemoBank:
        demos: list[DemoRecord] = []
        for item in records:
            if isinstance(item, DemoRecord):
                demos.append(item)
            elif isinstance(item, Sample):
                demos.append(item.to_demo())
            else:
                demos.append(DemoRecord.from_dict(item))
        source_counts: dict[str, int] = {}
        groups: set[str] = set()
        for d in demos:
            source_counts[d.source] = source_counts.get(d.source, 0) + 1
            groups.add(d.effective_group_id)
        version = fingerprint(
            {
                "name": name,
                "records": [(d.id, d.content_fingerprint(), d.source) for d in demos],
            },
            prefix="bank_",
            length=16,
        )
        bank_path: str | None = None
        manifest_path: str | None = None
        ref = BankRef(
            bank_id=name,
            version=version,
            size=len(demos),
            source_counts=source_counts,
            shortfalls={},
            dedup_removed=0,
            group_count=len(groups),
        )
        bank = cls(demos, ref=ref)
        if output_dir is not None:
            bank_path, manifest_path = bank.save(output_dir)
            bank.ref = BankRef(
                bank_id=ref.bank_id,
                version=ref.version,
                size=ref.size,
                source_counts=ref.source_counts,
                shortfalls=ref.shortfalls,
                dedup_removed=ref.dedup_removed,
                group_count=ref.group_count,
                path=bank_path,
                manifest_path=manifest_path,
            )
            DemoBank._MEMORY_STORE[bank.ref.version] = bank
        return bank

    @classmethod
    def build(
        cls,
        spec: BankSpec | dict[str, Any],
        *,
        base_dir: Path | None = None,
    ) -> BankRef:
        """Build a bank and return its reference."""
        bank, ref = cls._build_internal(spec, base_dir=base_dir)
        DemoBank._MEMORY_STORE[ref.version] = bank
        return ref

    @classmethod
    def build_and_open(
        cls,
        spec: BankSpec | dict[str, Any],
        *,
        base_dir: Path | None = None,
    ) -> tuple[DemoBank, BankRef]:
        bank, ref = cls._build_internal(spec, base_dir=base_dir)
        DemoBank._MEMORY_STORE[ref.version] = bank
        return bank, ref

    @classmethod
    def from_ref(cls, ref: BankRef) -> DemoBank:
        """Open a bank from memory or its saved path."""
        if ref.version in cls._MEMORY_STORE:
            return cls._MEMORY_STORE[ref.version]
        if ref.path and Path(ref.path).exists():
            return cls.load(ref.path, manifest_path=ref.manifest_path)
        raise FileNotFoundError(
            f"DemoBank {ref.bank_id!r} (version={ref.version}) is not in memory and has no valid path."
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        manifest_path: str | Path | None = None,
    ) -> DemoBank:
        p = Path(path)
        if p.is_dir():
            bank_file = p / "bank.jsonl"
            m_file = p / "manifest.json"
        else:
            bank_file = p
            m_file = Path(manifest_path) if manifest_path else p.parent / "manifest.json"

        rows = read_jsonl(bank_file)
        demos = [DemoRecord.from_dict(r) for r in rows]
        spec: BankSpec | None = None
        if m_file.exists():
            manifest = read_json(m_file)
            ref = BankRef.from_dict(manifest["bank_ref"])
            if manifest.get("spec"):
                spec = BankSpec.from_dict(manifest["spec"])
            return cls(demos, ref=ref, spec=spec)
        return cls.from_records(demos, name=bank_file.stem)

    def save(self, output_dir: str | Path) -> tuple[str, str]:
        out = ensure_dir(output_dir)
        bank_file = out / "bank.jsonl"
        manifest_file = out / "manifest.json"
        write_jsonl(bank_file, (d.to_dict() for d in self._records))
        updated_ref = BankRef(
            bank_id=self.ref.bank_id,
            version=self.ref.version,
            size=self.ref.size,
            source_counts=self.ref.source_counts,
            shortfalls=self.ref.shortfalls,
            dedup_removed=self.ref.dedup_removed,
            group_count=self.ref.group_count,
            path=str(bank_file.resolve()),
            manifest_path=str(manifest_file.resolve()),
        )
        self.ref = updated_ref
        manifest = {
            "bank_ref": updated_ref.to_dict(),
            "spec": self.spec.to_dict() if self.spec else None,
        }
        write_json(manifest_file, manifest)
        DemoBank._MEMORY_STORE[updated_ref.version] = self
        return str(bank_file.resolve()), str(manifest_file.resolve())

    @classmethod
    def _build_internal(
        cls,
        raw_spec: BankSpec | dict[str, Any],
        *,
        base_dir: Path | None = None,
    ) -> tuple[DemoBank, BankRef]:
        spec = raw_spec if isinstance(raw_spec, BankSpec) else BankSpec.from_dict(raw_spec)
        if not spec.sources:
            raise BankBuildError("BankSpec must define at least one source.")

        ex_ids = set(spec.exclude_ids)
        ex_groups = set(spec.exclude_group_ids)

        def _load_one(idx_and_src: tuple[int, BankSourceSpec]) -> tuple[int, list[tuple[DemoRecord, str]]]:
            idx, src_spec = idx_and_src
            raw_samples = load_samples_from_source_spec(src_spec, base_dir=base_dir)
            demos: list[DemoRecord] = []
            for s in raw_samples:
                if s.answer is None:
                    continue
                demo = s.to_demo()
                demos.append(demo)
            # Stable input order keeps sampling independent of worker scheduling.
            demos.sort(key=lambda d: (d.id, d.content_fingerprint()))
            tagged = [(d, _dedup_signature(d, spec.dedup_key)) for d in demos]
            return idx, tagged

        indexed_sources = list(enumerate(spec.sources))
        workers = max(1, int(spec.num_workers))
        if workers == 1 or len(indexed_sources) == 1:
            loaded_results = [_load_one(pair) for pair in indexed_sources]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                loaded_results = list(pool.map(_load_one, indexed_sources))
        # Source order determines which duplicate survives.
        loaded_results.sort(key=lambda item: item[0])

        # Preserve public IDs unless a source-local ID occurs in multiple namespaces.
        owners: dict[str, tuple[str, str]] = {}
        shared: set[str] = set()
        for _, tagged in loaded_results:
            for demo, _ in tagged:
                owner = (demo.source, demo.split)
                if owners.setdefault(demo.id, owner) != owner:
                    shared.add(demo.id)
        if shared:
            for _, tagged in loaded_results:
                for i, (demo, _) in enumerate(tagged):
                    if demo.id not in shared:
                        continue
                    key = "::".join(quote(v, safe="") for v in (demo.source, demo.split, demo.id))
                    if key in owners:
                        raise BankBuildError(f"Generated demo ID conflicts with existing ID {key!r}.")
                    if demo.id in ex_ids:
                        ex_ids.add(key)
                    scoped = replace(demo, id=key, metadata={**demo.metadata, "source_local_id": demo.id})
                    tagged[i] = (scoped, _dedup_signature(scoped, spec.dedup_key))

        if spec.group_isolation and (ex_ids or ex_groups):
            index = ResourceIndex(d for _, tagged in loaded_results for d, _ in tagged)
            ex_ids.update(index.excluded_ids(ids=ex_ids, groups=ex_groups))

        seen_sigs: set[str] = set()
        seen_ids: dict[str, DemoRecord] = {}
        dedup_removed = 0
        pools: list[list[DemoRecord]] = []

        for _, tagged in loaded_results:
            src_pool: list[DemoRecord] = []
            for demo, sig in tagged:
                if demo.id in ex_ids:
                    continue
                if demo.id in seen_ids:
                    if not spec.deduplicate or seen_ids[demo.id] != demo:
                        raise BankBuildError(f"Conflicting demo ID {demo.id!r}. Namespace source-local IDs.")
                    dedup_removed += 1
                    continue
                if spec.deduplicate and sig in seen_sigs:
                    dedup_removed += 1
                    continue
                seen_ids[demo.id] = demo
                if spec.deduplicate:
                    seen_sigs.add(sig)
                src_pool.append(demo)
            pools.append(src_pool)

        targets: dict[int, int] = {}
        ratio_entries: list[tuple[int, float]] = []
        fixed_total = 0

        for idx, src_spec in enumerate(spec.sources):
            avail = len(pools[idx])
            if src_spec.count is not None:
                targets[idx] = src_spec.count
                fixed_total += src_spec.count
            elif src_spec.fraction is not None:
                t = min(avail, int(round(avail * src_spec.fraction)))
                targets[idx] = t
                fixed_total += t
            elif src_spec.ratio is not None:
                ratio_entries.append((idx, float(src_spec.ratio)))
            else:
                targets[idx] = avail
                fixed_total += avail

        if ratio_entries:
            if spec.total_size is None:
                raise BankBuildError(
                    "BankSpec.total_size must be specified when any source uses `ratio`."
                )
            remaining = spec.total_size - fixed_total
            ratio_targets = _allocate_ratios(remaining, ratio_entries)
            targets.update(ratio_targets)
        elif spec.total_size is not None and fixed_total > spec.total_size:
            raise BankBuildError(
                f"Configured source allocations ({fixed_total}) exceed total_size ({spec.total_size})."
            )

        selected_all: list[DemoRecord] = []
        source_counts: dict[str, int] = {}
        shortfalls: dict[str, int] = {}

        for idx, src_spec in enumerate(spec.sources):
            pool = pools[idx]
            target = targets[idx]
            src_seed = _deterministic_seed(spec.seed, idx, src_spec.name)
            rng = random.Random(src_seed)

            if len(pool) < target:
                gap = target - len(pool)
                shortfalls[src_spec.name] = shortfalls.get(src_spec.name, 0) + gap
                if spec.strict_shortfall:
                    raise BankBuildError(
                        f"Source {src_spec.name!r} shortfall: requested {target}, available {len(pool)} (gap={gap})."
                    )
                chosen = list(pool)
                rng.shuffle(chosen)
            else:
                if target == len(pool):
                    chosen = list(pool)
                    rng.shuffle(chosen)
                elif target == 0:
                    chosen = []
                else:
                    chosen = rng.sample(pool, target)

            source_counts[src_spec.name] = source_counts.get(src_spec.name, 0) + len(chosen)
            selected_all.extend(chosen)

        groups = {d.effective_group_id for d in selected_all}
        version = fingerprint(
            {
                "name": spec.name,
                "seed": spec.seed,
                "total_size": spec.total_size,
                "deduplicate": spec.deduplicate,
                "dedup_key": spec.dedup_key,
                "records": [(d.id, d.content_fingerprint(), d.source) for d in selected_all],
            },
            prefix="bank_",
            length=16,
        )

        ref = BankRef(
            bank_id=spec.name,
            version=version,
            size=len(selected_all),
            source_counts=source_counts,
            shortfalls=shortfalls,
            dedup_removed=dedup_removed,
            group_count=len(groups),
        )
        bank = cls(selected_all, ref=ref, spec=spec)
        if spec.output_dir:
            out_dir = Path(spec.output_dir)
            if not out_dir.is_absolute() and base_dir is not None:
                out_dir = (base_dir / out_dir).resolve()
            bank.save(out_dir)
            ref = bank.ref
        return bank, ref
