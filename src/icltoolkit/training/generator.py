from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from ..core.exceptions import DataLeakageError, SupervisionFormatError
from ..core.io import ensure_dir, read_json, read_jsonl, write_json, write_jsonl
from ..core.isolation import ResourceIndex
from ..core.protocols import Selector
from ..core.registry import default_registry
from ..core.types import (
    ContentPart,
    DemoRecord,
    PromptConfig,
    Query,
    RenderedMessage,
    Sample,
)
from ..data.bank import DemoBank
from ..prompts.renderer import PromptRenderer
from ..retrieval.selectors import run_selector

IMAGE_PLACEHOLDER = "<image>"
SupervisionMode = Literal["query_only", "all_answers"]
SFTExportFormat = Literal["jsonl", "llamafactory_sharegpt"]


def _det_rng(seed: int, *tokens: object) -> random.Random:
    payload = f"sft:{seed}:" + ":".join(str(t) for t in tokens)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return random.Random(int(digest, 16))


def _allocate_mixture(total: int, mixture: dict[str, float]) -> list[str]:
    """Convert mixture weights to integer counts with a fixed total."""
    valid_modes = {"regular", "label_remap", "rule_induction"}
    unknown = set(mixture.keys()) - valid_modes
    if unknown:
        raise ValueError(f"Unsupported SFT mixture modes: {sorted(unknown)}. Valid: {sorted(valid_modes)}")
    positive = [(m, float(w)) for m, w in mixture.items() if float(w) > 0]
    if not positive:
        raise ValueError("SFT mixture must contain at least one positive weight.")
    total_w = sum(w for _, w in positive)
    exact = [(m, total * (w / total_w)) for m, w in positive]
    counts = {m: int(math.floor(val)) for m, val in exact}
    rem = total - sum(counts.values())
    order = sorted([(val - counts[m], -idx, m) for idx, (m, val) in enumerate(exact)], reverse=True)
    for _, _, m in order[:rem]:
        counts[m] += 1
    modes: list[str] = []
    for m, _ in positive:
        modes.extend([m] * counts[m])
    return modes


def _build_label_remap(
    demos: Sequence[DemoRecord],
    target_answer: str,
    label_vocab: Sequence[str],
    rng: random.Random,
) -> tuple[list[DemoRecord], str, dict[str, str]]:
    """Apply the same label permutation to every demo and the query."""
    present = sorted({*(d.answer for d in demos), target_answer})
    vocab = sorted(set(label_vocab) | set(present))
    if len(vocab) >= 2:
        shift = rng.randint(1, len(vocab) - 1)
        mapping = {lbl: vocab[(idx + shift) % len(vocab)] for idx, lbl in enumerate(vocab)}
    else:
        mapping = {lbl: f"CLASS_{idx + 1}" for idx, lbl in enumerate(present)}

    remapped_demos = [
        DemoRecord(
            id=d.id,
            parts=d.parts,
            answer=mapping.get(d.answer, d.answer),
            source=d.source,
            split=d.split,
            subset=d.subset,
            group_id=d.group_id,
            task_type=d.task_type,
            choices=dict(d.choices),
            metadata={**d.metadata, "original_answer": d.answer},
        )
        for d in demos
    ]
    return remapped_demos, mapping.get(target_answer, target_answer), mapping


def _apply_rule_induction(
    demos: Sequence[DemoRecord],
    target_answer: str,
    rng: random.Random,
) -> tuple[list[DemoRecord], str, dict[str, Any]]:
    """Apply one symbolic rule to the demonstrations and the target."""
    rules = ("bracket_tag", "prefix_rule", "reverse_chars", "upper_suffix")
    rule = rng.choice(rules)
    tag = rng.choice(["OK", "ANS", "R1", "TAG"])

    def _transform(ans: str) -> str:
        s = ans.strip()
        if rule == "bracket_tag":
            return f"[{tag}:{s}]"
        if rule == "prefix_rule":
            return f"{tag}-{s}"
        if rule == "reverse_chars":
            return s[::-1] if len(s) > 1 else f"{s}!"
        return f"{s.upper()}#{len(s)}"

    new_demos = [
        DemoRecord(
            id=d.id,
            parts=d.parts,
            answer=_transform(d.answer),
            source=d.source,
            split=d.split,
            subset=d.subset,
            group_id=d.group_id,
            task_type=d.task_type,
            choices=dict(d.choices),
            metadata={**d.metadata, "original_answer": d.answer},
        )
        for d in demos
    ]
    return new_demos, _transform(target_answer), {"rule": rule, "tag": tag}


def _parts_to_text_and_images(parts: Sequence[ContentPart]) -> tuple[str, list[str]]:
    chunks: list[str] = []
    images: list[str] = []
    for p in parts:
        if p.type == "image" and p.image_path:
            chunks.append(IMAGE_PLACEHOLDER)
            images.append(p.image_path)
        elif p.type == "text" and p.text is not None:
            chunks.append(p.text)
    return "\n".join(chunks) if any(p.type == "image" for p in parts) else "".join(chunks), images


def validate_supervision_compatibility(
    *,
    export_format: str,
    prompt_format: str,
    supervision: str,
) -> None:
    """Reject formats that cannot represent the requested supervision."""
    if supervision not in ("query_only", "all_answers"):
        raise SupervisionFormatError(
            f"Unsupported supervision mode {supervision!r}. Use 'query_only' or 'all_answers'."
        )
    if prompt_format not in ("single_turn_interleaved", "multi_turn_chat"):
        raise SupervisionFormatError(f"Unsupported prompt_format {prompt_format!r}.")

    if export_format == "jsonl":
        if prompt_format == "single_turn_interleaved" and supervision == "all_answers":
            raise SupervisionFormatError(
                "Cannot export `supervision='all_answers'` with `prompt.format='single_turn_interleaved'` "
                "because demonstration answers are embedded inside a single user turn and cannot be "
                "cleanly isolated as turn-level supervision targets. Use `prompt.format='multi_turn_chat'`."
            )
    elif export_format == "llamafactory_sharegpt":
        if prompt_format == "single_turn_interleaved" and supervision == "all_answers":
            raise SupervisionFormatError(
                "LLaMA-Factory ShareGPT with `single_turn_interleaved` only has one `gpt` turn "
                "(the final query answer) and cannot mark demonstration answers inside the `human` turn "
                "for `all_answers` supervision. Use `prompt.format='multi_turn_chat'` for `all_answers`."
            )
        if prompt_format == "multi_turn_chat" and supervision == "query_only":
            raise SupervisionFormatError(
                "LLaMA-Factory ShareGPT supervises ALL `gpt` turns by default, so `multi_turn_chat` "
                "cannot reliably enforce `supervision='query_only'` in ShareGPT format. "
                "Use `prompt.format='single_turn_interleaved'` for ShareGPT `query_only`, or export "
                "to `jsonl` format which carries explicit per-turn `supervised` flags."
            )
    else:
        raise SupervisionFormatError(f"Unsupported SFT export format: {export_format!r}")


class JsonlSFTExporter:
    """Write JSON Lines with explicit supervision flags."""

    name = "jsonl"

    def export(
        self,
        records: Sequence[dict[str, Any]],
        output_path: str | Path,
        *,
        supervision: str = "query_only",
        prompt_format: str = "single_turn_interleaved",
    ) -> dict[str, Any]:
        validate_supervision_compatibility(
            export_format=self.name,
            prompt_format=prompt_format,
            supervision=supervision,
        )
        rows: list[dict[str, Any]] = []
        for rec in records:
            messages_out: list[dict[str, Any]] = []
            images_out: list[str] = []
            supervision_spans: list[dict[str, Any]] = []

            rendered_msgs: Sequence[RenderedMessage] = rec["rendered_messages"]
            final_answer: str = rec["target_answer"]

            full_msgs = list(rendered_msgs) + [
                RenderedMessage(role="assistant", parts=(ContentPart.from_text(final_answer),))
            ]
            last_idx = len(full_msgs) - 1

            for idx, msg in enumerate(full_msgs):
                text_val, imgs = _parts_to_text_and_images(msg.parts)
                images_out.extend(imgs)
                if supervision == "query_only":
                    supervised = idx == last_idx and msg.role == "assistant"
                else:
                    supervised = msg.role == "assistant"
                messages_out.append(
                    {
                        "role": msg.role,
                        "content": text_val,
                        "supervised": supervised,
                    }
                )
                if supervised:
                    supervision_spans.append(
                        {
                            "message_index": idx,
                            "role": msg.role,
                            "char_length": len(text_val),
                        }
                    )

            rows.append(
                {
                    "id": rec["id"],
                    "mode": rec["mode"],
                    "prompt_format": prompt_format,
                    "supervision": supervision,
                    "messages": messages_out,
                    "images": images_out,
                    "supervision_spans": supervision_spans,
                    "metadata": rec["metadata"],
                }
            )

        out_path = write_jsonl(output_path, rows)
        return {
            "format": self.name,
            "path": str(out_path.resolve()),
            "count": len(rows),
            "supervision": supervision,
            "prompt_format": prompt_format,
        }


class LlamaFactoryShareGPTExporter:
    """Export text and image examples in LLaMA-Factory ShareGPT format."""

    name = "llamafactory_sharegpt"

    def export(
        self,
        records: Sequence[dict[str, Any]],
        output_path: str | Path,
        *,
        supervision: str = "query_only",
        prompt_format: str = "single_turn_interleaved",
    ) -> dict[str, Any]:
        validate_supervision_compatibility(
            export_format=self.name,
            prompt_format=prompt_format,
            supervision=supervision,
        )
        items: list[dict[str, Any]] = []
        for rec in records:
            conversations: list[dict[str, str]] = []
            images_out: list[str] = []
            rendered_msgs: Sequence[RenderedMessage] = rec["rendered_messages"]
            final_answer: str = rec["target_answer"]

            for msg in rendered_msgs:
                role = "human" if msg.role == "user" else "gpt" if msg.role == "assistant" else "system"
                text_val, imgs = _parts_to_text_and_images(msg.parts)
                images_out.extend(imgs)
                conversations.append({"from": role, "value": text_val})
            conversations.append({"from": "gpt", "value": final_answer})

            entry: dict[str, Any] = {
                "id": rec["id"],
                "conversations": conversations,
                "meta": {
                    "mode": rec["mode"],
                    "prompt_format": prompt_format,
                    "supervision": supervision,
                    **rec["metadata"],
                },
            }
            if images_out:
                entry["images"] = images_out
            items.append(entry)

        out_path = write_json(output_path, items)
        ds_key = Path(output_path).stem
        dataset_info = {
            ds_key: {
                "file_name": Path(output_path).name,
                "formatting": "sharegpt",
                "columns": {
                    "messages": "conversations",
                    **({"images": "images"} if any("images" in x for x in items) else {}),
                },
                "tags": {
                    "role_tag": "from",
                    "content_tag": "value",
                    "user_tag": "human",
                    "assistant_tag": "gpt",
                    "system_tag": "system",
                },
            }
        }
        info_path = write_json(Path(output_path).parent / "dataset_info.json", dataset_info)
        return {
            "format": self.name,
            "path": str(out_path.resolve()),
            "dataset_info_path": str(info_path.resolve()),
            "count": len(items),
            "supervision": supervision,
            "prompt_format": prompt_format,
        }


class SFTDataGenerator:
    """Build training examples from a separate labeled pool."""

    def __init__(
        self,
        *,
        bank: DemoBank,
        selector: Selector,
        prompt_config: PromptConfig | None = None,
        renderer: PromptRenderer | None = None,
    ) -> None:
        self.bank = bank
        self.selector = selector
        self.prompt_config = prompt_config or PromptConfig()
        self.renderer = renderer or PromptRenderer()

    def generate(
        self,
        train_samples: Sequence[Sample],
        *,
        k: int = 2,
        seed: int = 42,
        mixture: dict[str, float] | None = None,
        supervision: SupervisionMode = "query_only",
        formats: Sequence[SFTExportFormat] = ("jsonl", "llamafactory_sharegpt"),
        output_dir: str | Path,
        eval_queries: Sequence[Query | Sample] = (),
        eval_exclude_ids: Sequence[str] = (),
        eval_exclude_group_ids: Sequence[str] = (),
        max_samples: int | None = None,
    ) -> dict[str, Any]:
        # A bank record can connect training and evaluation through different images.
        eval_id_set = set(str(x) for x in eval_exclude_ids)
        eval_group_set = set(str(x) for x in eval_exclude_group_ids)
        resources = ResourceIndex([*self.bank.all(), *train_samples, *eval_queries])
        eval_id_set.update(resources.excluded_ids(
            eval_queries, ids=eval_id_set, groups=eval_group_set
        ))
        leaked_ids = [s.id for s in train_samples if s.id in eval_id_set]
        if leaked_ids:
            raise DataLeakageError(
                f"Evaluation targets share IDs, groups or media with training samples {leaked_ids[:5]}."
            )

        for fmt in formats:
            validate_supervision_compatibility(
                export_format=fmt,
                prompt_format=self.prompt_config.format,
                supervision=supervision,
            )

        labeled_train = [s for s in train_samples if s.answer is not None]
        if max_samples is not None:
            labeled_train = labeled_train[: max(0, int(max_samples))]
        if not labeled_train:
            raise ValueError("SFT training pool has no labeled samples.")

        mix = mixture or {"regular": 1.0}
        modes = _allocate_mixture(len(labeled_train), mix)
        rng_mix = _det_rng(seed, "mode_shuffle")
        rng_mix.shuffle(modes)

        # Held-out records must also stay out of the label vocabulary.
        safe_bank_view = self.bank.view().filter(
            exclude_ids=list(eval_id_set),
            exclude_group_ids=list(eval_group_set),
        )
        label_vocab = sorted(
            {*(d.answer for d in safe_bank_view.all()), *(str(s.answer) for s in labeled_train)}
        )

        built_records: list[dict[str, Any]] = []
        mode_counts: dict[str, int] = {}

        for idx, (sample, mode) in enumerate(zip(labeled_train, modes)):
            query = sample.to_query()
            assert sample.answer is not None
            target_answer = str(sample.answer)

            sel = run_selector(
                self.selector,
                query,
                safe_bank_view,
                k=k,
                seed=seed + idx,
                presentation_order=self.prompt_config.presentation_order,
                exclude_query_id=True,
                exclude_query_group=True,
            )
            demos = [safe_bank_view.get(did) for did in sel.demo_ids]
            item_rng = _det_rng(seed, idx, sample.id, mode)
            transform_info: dict[str, Any] = {}

            if mode == "label_remap":
                demos, target_answer, mapping = _build_label_remap(
                    demos, target_answer, label_vocab, item_rng
                )
                transform_info = {"label_remap": mapping}
            elif mode == "rule_induction":
                demos, target_answer, rule_info = _apply_rule_induction(
                    demos, target_answer, item_rng
                )
                transform_info = {"rule_induction": rule_info}

            rendered = self.renderer.render(
                query,
                demos,
                self.prompt_config,
                trace_mode="off",
            )
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
            built_records.append(
                {
                    "id": f"sft_{idx:05d}_{sample.id}",
                    "mode": mode,
                    "rendered_messages": rendered.messages,
                    "target_answer": target_answer,
                    "metadata": {
                        "train_sample_id": sample.id,
                        "group_id": sample.effective_group_id,
                        "bank_version": self.bank.version,
                        "selector_name": sel.selector_name,
                        "demo_ids": list(sel.demo_ids),
                        "actual_k": sel.actual_k,
                        "shortfall": sel.shortfall,
                        "request_fingerprint": rendered.request_fingerprint,
                        "image_order": list(rendered.image_order),
                        "transforms": transform_info,
                    },
                }
            )

        out_dir = ensure_dir(output_dir)
        exports: dict[str, Any] = {}
        for fmt in formats:
            exporter = default_registry.create("exporter", fmt)
            filename = "sft_train.jsonl" if fmt == "jsonl" else "sft_sharegpt.json"
            exports[fmt] = exporter.export(
                built_records,
                out_dir / filename,
                supervision=supervision,
                prompt_format=self.prompt_config.format,
            )

        manifest = {
            "count": len(built_records),
            "mode_counts": mode_counts,
            "supervision": supervision,
            "prompt_format": self.prompt_config.format,
            "bank_version": self.bank.version,
            "k": k,
            "seed": seed,
            "exports": exports,
        }
        write_json(out_dir / "sft_manifest.json", manifest)
        return manifest


def validate_sft_export(
    path: str | Path,
    *,
    export_format: SFTExportFormat,
    expected_supervision: SupervisionMode = "query_only",
    eval_exclude_ids: Sequence[str] = (),
    check_files_exist: bool = True,
) -> dict[str, Any]:
    """Read back exported records to check media order, supervision, and isolation."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Exported SFT file not found: {p}")

    eval_ids = set(str(x) for x in eval_exclude_ids)
    records = read_jsonl(p) if export_format == "jsonl" else read_json(p)
    if not isinstance(records, list):
        raise ValueError(f"Expected list of records in {p}")

    errors: list[str] = []
    total_images = 0
    total_supervised_turns = 0

    for idx, rec in enumerate(records):
        rec_id = rec.get("id", f"row_{idx}")
        meta = rec.get("metadata") if export_format == "jsonl" else rec.get("meta", {})
        train_id = str((meta or {}).get("train_sample_id", ""))
        if train_id and train_id in eval_ids:
            errors.append(f"{rec_id}: train_sample_id {train_id!r} overlaps eval_exclude_ids")

        images = rec.get("images") or []
        total_images += len(images)
        if check_files_exist:
            for img_path in images:
                if not str(img_path).startswith(("http://", "https://", "data:")) and not Path(img_path).is_file():
                    errors.append(f"{rec_id}: referenced image file missing: {img_path}")

        if export_format == "jsonl":
            msgs = rec.get("messages") or []
            placeholder_count = sum(str(m.get("content", "")).count(IMAGE_PLACEHOLDER) for m in msgs)
            if placeholder_count != len(images):
                errors.append(
                    f"{rec_id}: <image> placeholder count ({placeholder_count}) != images length ({len(images)})"
                )
            sup_indices = [i for i, m in enumerate(msgs) if m.get("supervised")]
            total_supervised_turns += len(sup_indices)
            if expected_supervision == "query_only":
                if sup_indices != [len(msgs) - 1] or msgs[-1].get("role") != "assistant":
                    errors.append(f"{rec_id}: query_only expected only final assistant supervised, got {sup_indices}")
            else:
                expected_indices = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
                if sup_indices != expected_indices or not sup_indices:
                    errors.append(f"{rec_id}: all_answers expected assistant indices {expected_indices}, got {sup_indices}")
        else:
            convs = rec.get("conversations") or []
            placeholder_count = sum(str(c.get("value", "")).count(IMAGE_PLACEHOLDER) for c in convs)
            if placeholder_count != len(images):
                errors.append(
                    f"{rec_id}: <image> placeholder count ({placeholder_count}) != images length ({len(images)})"
                )
            gpt_indices = [i for i, c in enumerate(convs) if c.get("from") == "gpt"]
            total_supervised_turns += len(gpt_indices)
            if expected_supervision == "query_only":
                if len(gpt_indices) != 1 or gpt_indices[0] != len(convs) - 1:
                    errors.append(
                        f"{rec_id}: ShareGPT query_only requires exactly 1 final gpt turn, got {gpt_indices}"
                    )
            else:
                if len(gpt_indices) < 1 or gpt_indices[-1] != len(convs) - 1:
                    errors.append(
                        f"{rec_id}: ShareGPT all_answers requires >=1 gpt turns ending with final gpt, got {gpt_indices}"
                    )

        recorded_order = (meta or {}).get("image_order")
        if recorded_order is not None and list(recorded_order) != list(images):
            errors.append(f"{rec_id}: exported images order differs from prompt image_order")

    return {
        "valid": len(errors) == 0,
        "format": export_format,
        "record_count": len(records),
        "total_images": total_images,
        "total_supervised_turns": total_supervised_turns,
        "errors": errors,
    }


default_registry.register("exporter", "jsonl", JsonlSFTExporter)
default_registry.register("exporter", "llamafactory_sharegpt", LlamaFactoryShareGPTExporter)
default_registry.register("exporter", "sharegpt", LlamaFactoryShareGPTExporter)
