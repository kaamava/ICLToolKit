from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any

from ...core.exceptions import VLMEvalKitIntegrationError

VLMEVALKIT_BASELINE_COMMIT = "3af744d122d4fff02dbd3edd663b34ca78957e7a"


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    resolved_name: str
    alias_name: str
    modality: str
    dataset_type: str
    dataset_class: str


@dataclass(frozen=True)
class VLMEvalKitDiscovery:
    available: bool
    baseline_commit: str = VLMEVALKIT_BASELINE_COMMIT
    models: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ()
    dataset_modalities: dict[str, str] = field(default_factory=dict)
    dataset_types: dict[str, str] = field(default_factory=dict)
    error: str | None = None


def is_vlmevalkit_installed() -> bool:
    try:
        importlib.import_module("vlmeval")
        return True
    except ImportError:
        return False


def discover_vlmevalkit(
    *,
    supported_vlm: dict[str, Any] | None = None,
    dataset_classes: list[type] | None = None,
    supported_datasets: list[str] | None = None,
) -> VLMEvalKitDiscovery:
    """Inspect registered models, datasets, and modalities."""
    if supported_vlm is None or (dataset_classes is None and supported_datasets is None):
        try:
            cfg_mod = importlib.import_module("vlmeval.config")
            ds_mod = importlib.import_module("vlmeval.dataset")
        except ImportError as exc:
            return VLMEvalKitDiscovery(
                available=False,
                error=(
                    "VLMEvalKit (`vlmeval`) is not installed. Install optional dependencies "
                    "with `pip install 'icltoolkit[vlmeval]'` and install VLMEvalKit "
                    f"(baseline commit {VLMEVALKIT_BASELINE_COMMIT[:7]})."
                ),
            )
        if supported_vlm is None:
            supported_vlm = getattr(cfg_mod, "supported_VLM", {})
        if dataset_classes is None:
            dataset_classes = list(getattr(ds_mod, "DATASET_CLASSES", []))
        if supported_datasets is None:
            supported_datasets = list(getattr(ds_mod, "SUPPORTED_DATASETS", []))

    models = tuple(sorted(str(k) for k in (supported_vlm or {}).keys()))
    ds_names: list[str] = []
    modalities: dict[str, str] = {}
    types: dict[str, str] = {}

    if dataset_classes:
        for cls in dataset_classes:
            cls_supported = cls.supported_datasets() if hasattr(cls, "supported_datasets") else []
            mod = str(getattr(cls, "MODALITY", "IMAGE")).upper()
            dtype = str(getattr(cls, "TYPE", "VQA")).upper()
            for dname in cls_supported:
                ds_names.append(str(dname))
                modalities[str(dname)] = mod
                types[str(dname)] = dtype

    for dname in supported_datasets or ():
        s = str(dname)
        if s not in modalities:
            ds_names.append(s)
            modalities[s] = "IMAGE"
            types[s] = "VQA"

    unique_ds = tuple(sorted(set(ds_names)))
    return VLMEvalKitDiscovery(
        available=True,
        models=models,
        datasets=unique_ds,
        dataset_modalities=modalities,
        dataset_types=types,
    )


def resolve_dataset_alias(
    dataset_name: str,
    *,
    data_config: dict[str, Any] | None = None,
    resolver: Any = None,
) -> DatasetInfo:
    """Resolve a dataset alias using the installed VLMEvalKit registry."""
    if resolver is None and is_vlmevalkit_installed():
        smp = importlib.import_module("vlmeval.smp")
        resolver = getattr(smp, "resolve_dataset_spec", None)

    if resolver is not None:
        spec = resolver(dataset_name, data_config or {})
        resolved = str(getattr(spec, "dataset_name", dataset_name))
        alias = str(getattr(spec, "dataset_alias_name", dataset_name))
        cls_name = str(getattr(spec, "dataset_class_name", "UnknownDataset"))
        ds_mod = importlib.import_module("vlmeval.dataset") if is_vlmevalkit_installed() else None
        modality = str(ds_mod.DATASET_MODALITY(resolved)).upper() if ds_mod and hasattr(ds_mod, "DATASET_MODALITY") else "IMAGE"
        dtype = str(ds_mod.DATASET_TYPE(resolved)).upper() if ds_mod and hasattr(ds_mod, "DATASET_TYPE") else "VQA"
        return DatasetInfo(
            name=dataset_name,
            resolved_name=resolved,
            alias_name=alias,
            modality=modality,
            dataset_type=dtype,
            dataset_class=cls_name,
        )

    return DatasetInfo(
        name=dataset_name,
        resolved_name=dataset_name,
        alias_name=dataset_name,
        modality="IMAGE",
        dataset_type="VQA",
        dataset_class="CustomDataset",
    )


def check_combination_supported(
    *,
    modality: str,
    dataset_type: str,
    execution_mode: str = "sync",
    prompt_format: str = "single_turn_interleaved",
    model_name: str = "",
    dataset_name: str = "",
    verified_combinations: set[tuple[str, str, str]] | None = None,
) -> None:
    """Require explicit verification for video, multi-turn, and async combinations."""
    mod = modality.upper()
    dtype = dataset_type.upper()
    mode = execution_mode.lower()
    verified = verified_combinations or set()
    combo_key = (model_name, dataset_name, mode)

    if mod == "VIDEO" and combo_key not in verified:
        raise VLMEvalKitIntegrationError(
            f"Video benchmark {dataset_name!r} (MODALITY=VIDEO) is gated in the initial release. "
            "Verify the (model, dataset, mode) combination explicitly before enabling."
        )
    if dtype == "MT" and combo_key not in verified:
        raise VLMEvalKitIntegrationError(
            f"Native multi-turn benchmark {dataset_name!r} (TYPE=MT) is gated in the initial release. "
            "Verify the (model, dataset, mode) combination explicitly before enabling."
        )
    if mode in ("async", "api_mode", "async_pipeline") and combo_key not in verified:
        raise VLMEvalKitIntegrationError(
            f"Dedicated async VLMEvalKit pipeline ({mode!r}) is gated in the initial release. "
            "Use sync single-turn path (`infer_data_job`) or standalone `openai_compat` backend, "
            "or explicitly register the verified combination."
        )
    if prompt_format == "multi_turn_chat" and mode == "sync" and combo_key not in verified:
        raise VLMEvalKitIntegrationError(
            "Native VLMEvalKit `infer_data_job` runs single-turn prompt structs; "
            "use `single_turn_interleaved` for VLMEvalKit sync inference or standalone `openai_compat` for multi-turn."
        )
