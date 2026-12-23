from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ...core.exceptions import PromptBudgetError, VLMEvalKitIntegrationError
from ...core.types import Episode, PromptConfig
from ...prompts.renderer import estimate_tokens


class ICLInjectedPrompt(list):
    """Mark prompts that already contain demonstrations."""

    def __init__(
        self,
        items: Sequence[dict[str, Any]],
        *,
        episode_id: str,
        injected_demo_ids: tuple[str, ...],
        instruction_added: bool,
    ) -> None:
        super().__init__(items)
        self.episode_id = episode_id
        self.injected_demo_ids = injected_demo_ids
        self.instruction_added = instruction_added


class EpisodeBinder:
    """Bind episodes by dataset and native index, even when questions repeat."""

    def __init__(self, episodes: Sequence[Episode], *, default_dataset: str = "default") -> None:
        self._by_key: dict[tuple[str, str], Episode] = {}
        self.default_dataset = default_dataset
        self.prompts: dict[str, ICLInjectedPrompt] = {}
        for ep in episodes:
            ds = ep.dataset_name or default_dataset
            idx = str(ep.native_index) if ep.native_index is not None else ep.query.id
            key = (ds, idx)
            if key in self._by_key:
                raise VLMEvalKitIntegrationError(
                    f"Duplicate Episode binding for (dataset={ds!r}, index={idx!r})."
                )
            self._by_key[key] = ep

    def get(self, dataset_name: str, native_index: Any) -> Episode | None:
        key = (dataset_name, str(native_index))
        return self._by_key.get(key)

    def require(self, dataset_name: str, native_index: Any) -> Episode:
        ep = self.get(dataset_name, native_index)
        if ep is None:
            raise VLMEvalKitIntegrationError(
                f"No Episode bound for dataset={dataset_name!r}, index={native_index!r}."
            )
        return ep

    def keys(self) -> list[tuple[str, str]]:
        return list(self._by_key.keys())

    def episodes(self) -> list[Episode]:
        return list(self._by_key.values())


def _normalize_native_struct(struct: Any) -> list[dict[str, Any]]:
    if isinstance(struct, ICLInjectedPrompt):
        return struct
    if isinstance(struct, str):
        return [{"type": "text", "value": struct}]
    if isinstance(struct, dict):
        return [dict(struct)]
    if isinstance(struct, list):
        out: list[dict[str, Any]] = []
        for item in struct:
            if isinstance(item, dict):
                out.append(dict(item))
            elif isinstance(item, str):
                out.append({"type": "text", "value": item})
            else:
                raise VLMEvalKitIntegrationError(f"Unsupported native prompt element: {type(item)}")
        return out
    raise VLMEvalKitIntegrationError(f"Unsupported native build_prompt return type: {type(struct)}")


def inject_demos_into_native_prompt(
    native_struct: Any,
    episode: Episode,
) -> ICLInjectedPrompt:
    """Prepend demos once and preserve the native query for zero-shot runs."""
    if isinstance(native_struct, ICLInjectedPrompt):
        return native_struct

    native_items = _normalize_native_struct(native_struct)
    cfg: PromptConfig = episode.prompt_config

    if len(episode.demos) == 0:
        _check_vlmeval_budget(native_items, cfg, episode.query.id)
        return ICLInjectedPrompt(
            native_items,
            episode_id=episode.episode_id,
            injected_demo_ids=(),
            instruction_added=False,
        )

    prefix: list[dict[str, Any]] = []
    instruction_added = False
    if cfg.add_instruction and cfg.instruction:
        prefix.append({"type": "text", "value": cfg.instruction + cfg.separator})
        instruction_added = True

    for demo_idx, demo in enumerate(episode.demos):
        if cfg.demo_prefix:
            prefix.append(
                {"type": "text", "value": cfg.demo_prefix.format(index=demo_idx + 1, id=demo.id)}
            )
        for part in demo.parts:
            if part.type == "image" and part.image_path:
                prefix.append({"type": "image", "value": part.image_path})
            elif part.type == "text" and part.text is not None:
                prefix.append({"type": "text", "value": part.text})
        prefix.append(
            {"type": "text", "value": f"\n{cfg.answer_prefix}{demo.answer}{cfg.separator}"}
        )

    if cfg.query_prefix:
        prefix.append({"type": "text", "value": cfg.query_prefix})

    combined = prefix + native_items
    _check_vlmeval_budget(combined, cfg, episode.query.id)
    return ICLInjectedPrompt(
        combined,
        episode_id=episode.episode_id,
        injected_demo_ids=episode.demo_ids,
        instruction_added=instruction_added,
    )


def _check_vlmeval_budget(items: Sequence[dict[str, Any]], cfg: PromptConfig, query_id: str) -> None:
    num_images = sum(1 for x in items if x.get("type") == "image")
    char_count = sum(len(str(x.get("value", ""))) for x in items if x.get("type") == "text")
    est_tokens = estimate_tokens(char_count, num_images)
    if cfg.max_images is not None and num_images > cfg.max_images:
        raise PromptBudgetError(
            f"VLMEvalKit prompt image count ({num_images}) exceeds max_images ({cfg.max_images}) for {query_id!r}."
        )
    if cfg.max_chars is not None and char_count > cfg.max_chars:
        raise PromptBudgetError(
            f"VLMEvalKit prompt char count ({char_count}) exceeds max_chars ({cfg.max_chars}) for {query_id!r}."
        )
    if cfg.max_estimated_tokens is not None and est_tokens > cfg.max_estimated_tokens:
        raise PromptBudgetError(
            f"VLMEvalKit prompt estimated tokens ({est_tokens}) exceeds max_estimated_tokens "
            f"({cfg.max_estimated_tokens}) for {query_id!r}."
        )


def _extract_line_index(line: Any, dataset_obj: Any = None) -> Any:
    if isinstance(line, int) and dataset_obj is not None and hasattr(dataset_obj, "data"):
        row = dataset_obj.data.iloc[line]
        return row["index"]
    if isinstance(line, dict) or hasattr(line, "__getitem__"):
        return line["index"]
    raise VLMEvalKitIntegrationError(f"Cannot extract native `index` from dataset row: {type(line)}")


class ICLDatasetWrapper:
    """Inject demonstrations after the dataset builds its native prompt."""

    def __init__(self, dataset: Any, binder: EpisodeBinder) -> None:
        self._dataset = dataset
        # Upstream adds predictions and drops images in place.
        self.data = dataset.data.copy(deep=True)
        self._binder = binder
        self.injection_log: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dataset, name)

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int) -> Any:
        return self._dataset[idx]

    def build_prompt(self, line: Any) -> Any:
        idx = _extract_line_index(line, self._dataset)
        ds_name = str(getattr(self._dataset, "dataset_name", self._binder.default_dataset))
        ep = self._binder.require(ds_name, idx)
        if ep.episode_id in self._binder.prompts:
            return self._binder.prompts[ep.episode_id]
        native = self._dataset.build_prompt(line)
        if isinstance(native, ICLInjectedPrompt):
            if native.episode_id != ep.episode_id:
                raise VLMEvalKitIntegrationError("Delegated prompt belongs to a different Episode.")
            return native
        injected = inject_demos_into_native_prompt(native, ep)
        self.injection_log.append(
            {
                "site": "dataset.build_prompt",
                "dataset_name": ds_name,
                "native_index": idx,
                "episode_id": ep.episode_id,
                "demo_ids": list(ep.demo_ids),
            }
        )
        return injected


class ICLModelWrapper:
    """Support custom model prompts and delegation to the dataset wrapper."""

    def __init__(self, model: Any, binder: EpisodeBinder) -> None:
        self._model = model
        self._binder = binder
        self.injection_log: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def use_custom_prompt(self, dataset: str) -> bool:
        if hasattr(self._model, "use_custom_prompt"):
            return bool(self._model.use_custom_prompt(dataset))
        return False

    def set_dump_image(self, dump_image_func: Any) -> None:
        if hasattr(self._model, "set_dump_image"):
            self._model.set_dump_image(dump_image_func)

    def dump_image(self, line: Any, dataset: str | None = None) -> Any:
        return self._model.dump_image(line, dataset)

    def build_prompt(self, line: Any, dataset: str | None = None) -> Any:
        idx = _extract_line_index(line)
        ds_name = str(dataset or self._binder.default_dataset)
        ep = self._binder.require(ds_name, idx)
        if ep.episode_id in self._binder.prompts:
            return self._binder.prompts[ep.episode_id]
        native = self._model.build_prompt(line, dataset=dataset)
        if isinstance(native, ICLInjectedPrompt):
            if native.episode_id != ep.episode_id:
                raise VLMEvalKitIntegrationError("Delegated prompt belongs to a different Episode.")
            return native
        injected = inject_demos_into_native_prompt(native, ep)
        self.injection_log.append(
            {
                "site": "model.build_prompt",
                "dataset_name": ds_name,
                "native_index": idx,
                "episode_id": ep.episode_id,
                "demo_ids": list(ep.demo_ids),
            }
        )
        return injected

    def generate(self, message: Any, dataset: str | None = None) -> Any:
        return self._model.generate(message=message, dataset=dataset)
