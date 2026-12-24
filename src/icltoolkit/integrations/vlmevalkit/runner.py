from __future__ import annotations

import copy
import importlib
import os
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from ...backends.openai_compat import OpenAICompatBackend
from ...core.exceptions import VLMEvalKitIntegrationError
from ...core.fingerprint import fingerprint
from ...core.inference import backend_fingerprint
from ...core.io import archive_results, ensure_dir, read_json, write_json
from ...core.types import ContentPart, Episode, RenderedMessage, RenderedRequest
from ...evaluation.requests import execute_requests
from ...prompts.renderer import compute_request_fingerprint
from .discovery import (
    VLMEVALKIT_BASELINE_COMMIT,
    check_combination_supported,
    is_vlmevalkit_installed,
)
from .wrappers import EpisodeBinder, ICLDatasetWrapper, ICLModelWrapper

VLMEVAL_FAIL_MSG = "Failed to obtain answer via API."
SUBMISSION_ONLY_DATASETS = frozenset(
    {
        "MMMU_TEST",
        "VisualOverload",
        "DocVQA_TEST",
        "InfoVQA_TEST",
        "Q-Bench1_TEST",
        "A-Bench_TEST",
        "AesBench_TEST",
    }
)


def _load_table(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return list(read_json(path))
    if suffix == ".jsonl":
        from ...core.io import read_jsonl

        return read_jsonl(path)
    import pandas as pd

    if suffix == ".xlsx":
        df = pd.read_excel(path, dtype={"index": object})
    elif suffix == ".tsv":
        df = pd.read_csv(path, sep="\t", dtype={"index": str})
    elif suffix == ".csv":
        df = pd.read_csv(path, dtype={"index": str})
    elif suffix == ".pkl":
        df = pd.read_pickle(path)
    else:
        raise VLMEvalKitIntegrationError(f"Unsupported result file format: {path}")
    return df.to_dict(orient="records")


def _dump_table(rows: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".json":
        return write_json(path, rows)
    if suffix == ".jsonl":
        from ...core.io import write_jsonl

        return write_jsonl(path, rows)
    import pandas as pd

    df = pd.DataFrame(rows)
    if suffix == ".xlsx":
        df.to_excel(path, index=False)
    elif suffix == ".tsv":
        df.to_csv(path, sep="\t", index=False)
    elif suffix == ".csv":
        df.to_csv(path, index=False)
    elif suffix == ".pkl":
        df.to_pickle(path)
    else:
        raise VLMEvalKitIntegrationError(f"Unsupported result file format: {path}")
    return path


def _is_failed_prediction(value: Any) -> bool:
    if value is None:
        return True
    s = str(value)
    if s.strip().lower() in ("", "nan", "<na>"):
        return True
    return VLMEVAL_FAIL_MSG in s or s.startswith("Failed to obtain answer")


def _valid_index(value: Any) -> bool:
    return value is not None and str(value).strip().lower() not in ("", "nan", "<na>", "nat")


def audit_result_rows(
    expected_indices: list[Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Count only unambiguous successes by native index."""
    expected = [str(i) for i in expected_indices]
    counts = Counter(str(r["index"]) for r in rows if _valid_index(r.get("index")))
    malformed = len(rows) - sum(counts.values())
    duplicates = sorted(k for k, count in counts.items() if count > 1)
    unexpected = sorted(set(counts) - set(expected))
    by_key = {
        str(r["index"]): r
        for r in rows
        if _valid_index(r.get("index")) and counts[str(r["index"])] == 1
    }
    missing = [k for k in expected if k not in counts]
    failed, uncertain, ok = [], [], []
    for key in expected:
        row = by_key.get(key)
        if row is None:
            continue
        status = row.get("icl_status", "ok")
        if status == "uncertain_timeout":
            uncertain.append(key)
        elif status != "ok" or _is_failed_prediction(row.get("prediction")):
            failed.append(key)
        else:
            ok.append(key)

    invalid_expected = len(expected) != len(set(expected)) or not all(
        map(_valid_index, expected_indices)
    )
    return {
        "total": len(expected),
        "ok_count": len(ok),
        "coverage": len(ok) / len(expected) if expected else 0.0,
        "missing_indices": missing,
        "duplicate_indices": duplicates,
        "unexpected_indices": unexpected,
        "malformed_count": malformed,
        "failed_indices": failed,
        "uncertain_indices": uncertain,
        "complete": bool(expected)
        and len(ok) == len(expected)
        and not (invalid_expected or malformed or duplicates or unexpected),
        "by_key": by_key,
    }


def _validate_row_ids(expected: list[Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    audit = audit_result_rows(expected, rows)
    if audit["duplicate_indices"] or audit["unexpected_indices"] or audit["malformed_count"]:
        raise VLMEvalKitIntegrationError(
            f"Invalid native result IDs. Duplicates={audit['duplicate_indices'][:5]}, "
            f"unexpected={audit['unexpected_indices'][:5]}, malformed={audit['malformed_count']}."
        )
    return audit


def _struct_to_rendered_request(struct: list[dict[str, Any]]) -> RenderedRequest:
    parts: list[ContentPart] = []
    image_order: list[str] = []
    for item in struct:
        if item.get("type") == "image":
            val = str(item["value"])
            parts.append(ContentPart.from_image(val))
            image_order.append(val)
        elif item.get("type") == "text":
            parts.append(ContentPart.from_text(str(item.get("value", ""))))
        else:
            raise VLMEvalKitIntegrationError(
                f"Unsupported native prompt type {item.get('type')!r}."
            )
    msg = RenderedMessage(role="user", parts=tuple(parts))
    return RenderedRequest(
        messages=(msg,),
        format="single_turn_interleaved",
        request_fingerprint=compute_request_fingerprint(
            (msg,), prompt_format="single_turn_interleaved"
        ),
        image_order=tuple(image_order),
        trace=None,
    )


def _slice_dataset(dataset: Any, keep_index_strs: set[str]) -> Any:
    sliced = copy.copy(dataset)
    df = dataset.data
    mask = [str(x) in keep_index_strs for x in df["index"]]
    sliced.data = df.loc[mask].copy().reset_index(drop=True)
    return sliced


def _build_native_prompt_for_row(
    wrapped_dataset: ICLDatasetWrapper,
    wrapped_model: ICLModelWrapper | None,
    row: Any,
    dataset_name: str,
) -> list[dict[str, Any]]:
    if getattr(wrapped_dataset, "force_use_dataset_prompt", False):
        return wrapped_dataset.build_prompt(row)
    if wrapped_model is not None and wrapped_model.use_custom_prompt(dataset_name):
        return wrapped_model.build_prompt(row, dataset=dataset_name)
    return wrapped_dataset.build_prompt(row)


class VLMEvalKitAdapterRunner:
    """Run native or API inference and gate evaluation on complete index coverage."""

    def __init__(
        self,
        *,
        infer_job_fn: Any = None,
        verified_combinations: set[tuple[str, str, str]] | None = None,
    ) -> None:
        self._infer_job_fn = infer_job_fn
        self.verified_combinations = set(verified_combinations or ())

    def _get_infer_data_job(self):
        if self._infer_job_fn is not None:
            return self._infer_job_fn
        if not is_vlmevalkit_installed():
            raise VLMEvalKitIntegrationError(
                "VLMEvalKit is not installed; cannot call native `infer_data_job`."
            )
        inf_mod = importlib.import_module("vlmeval.inference")
        return inf_mod.infer_data_job

    def run(
        self,
        *,
        dataset: Any,
        model: Any,
        model_name: str,
        episodes: list[Episode],
        work_dir: str | Path,
        result_file: str | Path | None = None,
        execution_mode: str = "sync",
        dry_run: bool = False,
        run_eval: bool = True,
        retry_failed: bool = True,
        retry_uncertain: bool = False,
        judge_kwargs: dict[str, Any] | None = None,
        api_nproc: int = 4,
    ) -> dict[str, Any]:
        dataset_name = str(getattr(dataset, "dataset_name", "custom"))
        modality = str(getattr(dataset, "MODALITY", "IMAGE"))
        dataset_type = str(getattr(dataset, "TYPE", "VQA"))
        prompt_format = episodes[0].prompt_config.format if episodes else "single_turn_interleaved"

        check_combination_supported(
            modality=modality,
            dataset_type=dataset_type,
            execution_mode=execution_mode,
            prompt_format=prompt_format,
            model_name=model_name,
            dataset_name=dataset_name,
            verified_combinations=self.verified_combinations,
        )

        out_dir = ensure_dir(work_dir)
        res_path = (
            Path(result_file)
            if result_file is not None
            else out_dir / f"{model_name}_{dataset_name}.xlsx"
        )
        manifest_path = res_path.with_suffix(res_path.suffix + ".icl_manifest.json")

        if "index" not in dataset.data:
            raise VLMEvalKitIntegrationError("Dataset is missing its native index column.")
        expected_indices = dataset.data["index"].tolist()
        expected = {(dataset_name, str(idx)) for idx in expected_indices}
        binder = EpisodeBinder(episodes, default_dataset=dataset_name)
        if (
            not expected
            or len(expected) != len(expected_indices)
            or not all(map(_valid_index, expected_indices))
            or set(binder.keys()) != expected
            or any(not ep.episode_id.strip() or not ep.query.id.strip() for ep in episodes)
            or len({ep.episode_id for ep in episodes}) != len(episodes)
            or len({ep.query.id for ep in episodes}) != len(episodes)
        ):
            raise VLMEvalKitIntegrationError(
                "Require one unique Episode and query per nonempty (dataset, native index). "
                f"Missing={sorted(expected - set(binder.keys()))[:5]}, "
                f"unexpected={sorted(set(binder.keys()) - expected)[:5]}."
            )
        wrapped_dataset = ICLDatasetWrapper(dataset, binder)
        is_standalone_api = isinstance(model, OpenAICompatBackend)
        wrapped_model = None if is_standalone_api else ICLModelWrapper(model, binder)
        if wrapped_model is not None and hasattr(dataset, "dump_image"):
            wrapped_model.set_dump_image(dataset.dump_image)

        # Fingerprint and send the same native prompt.
        previews = []
        request_keys = []
        rendered_by_id = {}
        for i, idx in enumerate(expected_indices):
            ep = binder.require(dataset_name, idx)
            struct = _build_native_prompt_for_row(
                wrapped_dataset, wrapped_model, wrapped_dataset.data.iloc[i], dataset_name
            )
            binder.prompts[ep.episode_id] = struct
            rendered = _struct_to_rendered_request(struct)
            request_keys.append((str(idx), ep.episode_fingerprint, rendered.request_fingerprint))
            if is_standalone_api:
                rendered_by_id[ep.episode_id] = rendered
            if dry_run:
                previews.append(
                    {
                        "index": idx,
                        "num_parts": len(struct),
                        "images": list(rendered.image_order),
                        "text_preview": "".join(
                            str(x.get("value", "")) for x in struct if x.get("type") == "text"
                        )[:300],
                    }
                )
        run_fp = fingerprint(
            {
                "baseline_commit": VLMEVALKIT_BASELINE_COMMIT,
                "dataset_name": dataset_name,
                "model_name": model_name,
                "backend": backend_fingerprint(model, native_model=model_name),
                "requests": request_keys,
                "split_think": os.getenv("SPLIT_THINK", ""),
            },
            prefix="vlmeval_",
            length=40,
        )
        if dry_run:
            return {
                "dry_run": True,
                "run_fingerprint": run_fp,
                "dataset_name": dataset_name,
                "model_name": model_name,
                "previews": previews,
                "reused_without_infer": False,
            }

        existing_manifest = read_json(manifest_path) if manifest_path.exists() else {}
        same_run = res_path.exists() and existing_manifest.get("run_fingerprint") == run_fp
        existing_rows = _load_table(res_path) if same_run else []
        audit = _validate_row_ids(expected_indices, existing_rows)
        need_keys = set(audit["missing_indices"])
        if retry_failed:
            need_keys.update(audit["failed_indices"])
        if retry_uncertain:
            need_keys.update(audit["uncertain_indices"])
        reused_without_infer = same_run and audit["complete"]
        backfilled_indices = sorted(need_keys) if same_run else []

        if need_keys:
            sub = _slice_dataset(dataset, need_keys) if same_run else dataset
            active_ds = ICLDatasetWrapper(sub, binder) if same_run else wrapped_dataset
            # Use a clean directory to prevent upstream reuse of old predictions or shards.
            # Keep it on the destination filesystem for atomic replacement.
            ensure_dir(res_path.parent)
            with tempfile.TemporaryDirectory(dir=res_path.parent, prefix=".icl_infer_") as tmp:
                staged = Path(tmp) / res_path.name
                if is_standalone_api:
                    self._run_standalone_api(
                        active_ds,
                        model,
                        binder,
                        dataset_name,
                        staged,
                        rendered_by_id,
                        res_path.parent / f".{res_path.name}.requests",
                        retry_failed=retry_failed,
                        retry_uncertain=retry_uncertain,
                    )
                else:
                    self._get_infer_data_job()(
                        model=wrapped_model,
                        work_dir=tmp,
                        model_name=model_name,
                        dataset=active_ds,
                        result_file=str(staged),
                        api_nproc=api_nproc,
                        retry_failed=retry_failed,
                        dataset_name=dataset_name,
                    )
                if not staged.is_file():
                    raise VLMEvalKitIntegrationError("Native inference produced no result file.")
                fresh = _load_table(staged)
                _validate_row_ids(sorted(need_keys), fresh)
                if same_run:
                    merged = self._merge_rows_by_id(existing_rows, fresh, expected_indices)
                    _dump_table(merged, staged)
                final_rows = _load_table(staged)
                final_audit = _validate_row_ids(expected_indices, final_rows)
                # A crash between writes must leave the new table unbound.
                if manifest_path.exists():
                    if res_path.is_file() and not same_run:
                        archive_results(manifest_path, [res_path])
                    write_json(manifest_path, {"state": "publishing"})
                os.replace(staged, res_path)
                write_json(
                    manifest_path,
                    {
                        "run_fingerprint": run_fp,
                        "baseline_commit": VLMEVALKIT_BASELINE_COMMIT,
                        "dataset_name": dataset_name,
                        "model_name": model_name,
                        "expected_indices": [str(x) for x in expected_indices],
                        "result_file": str(res_path.resolve()),
                        "audit": {k: v for k, v in final_audit.items() if k != "by_key"},
                    },
                )
        else:
            final_rows, final_audit = existing_rows, audit

        eval_result: Any = None
        judge_status = "skipped"
        submission_file: str | None = None

        if not final_audit["complete"]:
            judge_status = "partial"
        elif run_eval:
            if dataset_name in SUBMISSION_ONLY_DATASETS or "MMT-Bench_ALL" in dataset_name:
                judge_status = "submission_only"
                if hasattr(dataset, "export_submission"):
                    submission_file = str(dataset.export_submission(str(res_path)))
            else:
                try:
                    eval_result = dataset.evaluate(str(res_path), **(judge_kwargs or {}))
                    judge_status = "ok"
                except Exception as exc:
                    msg = str(exc)
                    if any(
                        tok in msg.lower()
                        for tok in (
                            "judge",
                            "api_key",
                            "openai_api_key",
                            "missing key",
                            "unavailable",
                        )
                    ):
                        judge_status = "unavailable"
                        eval_result = {
                            "judge_error": "Judge unavailable",
                            "predictions_preserved": True,
                        }
                    else:
                        raise

        return {
            "dry_run": False,
            "run_fingerprint": run_fp,
            "dataset_name": dataset_name,
            "model_name": model_name,
            "result_file": str(res_path.resolve()),
            "manifest_file": str(manifest_path.resolve()),
            "reused_without_infer": reused_without_infer,
            "backfilled_indices": backfilled_indices,
            "audit": {k: v for k, v in final_audit.items() if k != "by_key"},
            "judge_status": judge_status,
            "submission_file": submission_file,
            "eval_result": eval_result,
            "rows": final_rows,
        }

    def _run_standalone_api(
        self,
        wrapped_dataset: ICLDatasetWrapper,
        backend: OpenAICompatBackend,
        binder: EpisodeBinder,
        dataset_name: str,
        result_path: Path,
        rendered_by_id: dict[str, RenderedRequest],
        checkpoint_dir: Path,
        *,
        retry_failed: bool,
        retry_uncertain: bool,
    ) -> None:
        rows = wrapped_dataset.data.drop(columns=["image"], errors="ignore").to_dict(
            orient="records"
        )
        items = []
        for row in rows:
            ep = binder.require(dataset_name, row["index"])
            req = rendered_by_id[ep.episode_id]
            # The native query may differ from the standalone renderer's output.
            items.append((replace(ep, request_fingerprint=req.request_fingerprint), req))
        preds = execute_requests(
            items,
            backend,
            checkpoint_dir=checkpoint_dir,
            retry_failed=retry_failed,
            retry_uncertain=retry_uncertain,
        )
        for row, rec in zip(rows, preds, strict=True):
            row["icl_status"] = rec.status
            row["prediction"] = rec.prediction if rec.status == "ok" else VLMEVAL_FAIL_MSG
            if rec.extra_records is not None:
                row["extra_records"] = rec.extra_records
        _dump_table(rows, result_path)

    @staticmethod
    def _merge_rows_by_id(
        existing_rows: list[dict[str, Any]],
        new_rows: list[dict[str, Any]],
        expected_indices: list[Any],
    ) -> list[dict[str, Any]]:
        """Merge validated rows in the original dataset order."""
        merged = {str(r["index"]): r for r in existing_rows}
        merged.update({str(r["index"]): r for r in new_rows})
        return [merged[str(i)] for i in expected_indices if str(i) in merged]
