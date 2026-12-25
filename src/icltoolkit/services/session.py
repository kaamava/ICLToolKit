from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..backends import build_backend_from_config
from ..core.config import load_config, redact_secrets, resolve_config_path
from ..core.exceptions import ConfigError, StalePredictionError
from ..core.fingerprint import fingerprint
from ..core.io import archive_results, ensure_dir, read_json, write_json, write_jsonl
from ..core.protocols import ModelBackend, Scorer, Selector
from ..core.types import (
    BankRef,
    BankSpec,
    Episode,
    EpisodePlan,
    EvalReport,
    PredictionRecord,
    PromptConfig,
    Query,
    ReferenceLabel,
    Sample,
)
from ..data.bank import DemoBank
from ..data.sources import JsonlDataSource
from ..diagnosis.explain import DEFAULT_PROBES, explain_plan
from ..diagnosis.perturbations import build_diagnostic_plan, compare_paired_reports
from ..evaluation.runner import EvaluationRunner, load_predictions, save_predictions, score_predictions
from ..evaluation.scorers import build_scorer_from_config
from ..prompts.renderer import PromptRenderer, TraceMode
from ..retrieval.selectors import QuotaCompositeSelector, build_selector_from_config
from ..training.generator import SFTDataGenerator, SFTExportFormat, SupervisionMode
from .pipeline import ICLPipeline


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_labels(path: Path, labels: dict[str, ReferenceLabel]) -> Path:
    return write_json(path, {qid: lbl.to_dict() for qid, lbl in labels.items()})


def _load_labels(path: Path) -> dict[str, ReferenceLabel]:
    if not path.exists():
        return {}
    raw = read_json(path)
    return {qid: ReferenceLabel.from_dict(v) for qid, v in raw.items()}


def split_queries_and_labels(
    items: Sequence[Sample | Query | dict[str, Any]],
) -> tuple[list[Query], dict[str, ReferenceLabel]]:
    """Separate model inputs from reference labels by query ID."""
    queries: list[Query] = []
    labels: dict[str, ReferenceLabel] = {}
    seen: set[str] = set()
    for item in items:
        if isinstance(item, dict):
            item = Sample.from_dict(item)
        query = item if isinstance(item, Query) else item.to_query()
        if not query.id.strip() or query.id in seen:
            raise ConfigError(f"Empty or duplicate query ID {query.id!r}.")
        seen.add(query.id)
        queries.append(query)
        if isinstance(item, Sample):
            ref = item.to_reference_label()
            if ref is not None:
                labels[ref.query_id] = ref
    return queries, labels


def plan_labels_path(plan: Path) -> Path:
    """Keep run labels in labels.json and isolate named UI snapshots."""
    return plan.with_name("labels.json" if plan.name == "plan.json" else f"{plan.name}.labels.json")


def _resolve_plan_path(plan_or_dir: str | Path) -> Path:
    p = Path(plan_or_dir)
    if p.is_dir():
        return p / "plan.json"
    return p


class Session:
    """Coordinate bank selection, batch evaluation, and training export."""

    def __init__(
        self,
        *,
        bank: DemoBank | BankRef,
        selector: Selector | dict[str, Any] | None = None,
        backend: ModelBackend | dict[str, Any] | None = None,
        scorer: Scorer | str | dict[str, Any] | None = None,
        prompt_config: PromptConfig | dict[str, Any] | None = None,
        renderer: PromptRenderer | None = None,
    ) -> None:
        self.bank: DemoBank = bank if isinstance(bank, DemoBank) else DemoBank.from_ref(bank)
        self.selector: Selector = build_selector_from_config(selector)
        self.backend: ModelBackend = build_backend_from_config(backend)
        self.scorer: Scorer = build_scorer_from_config(scorer)
        self.prompt_config: PromptConfig = (
            prompt_config
            if isinstance(prompt_config, PromptConfig)
            else PromptConfig.from_dict(prompt_config)
        )
        self.renderer: PromptRenderer = renderer or PromptRenderer()
        self.pipeline = ICLPipeline(
            bank=self.bank,
            selector=self.selector,
            backend=self.backend,
            prompt_config=self.prompt_config,
            renderer=self.renderer,
        )
        self.runner = EvaluationRunner(renderer=self.renderer)

    def plan(
        self,
        queries: Sequence[Query | Sample | dict[str, Any]],
        *,
        k: int = 2,
        seed: int | None = 42,
        demo_ids_by_query: dict[str, Sequence[str]] | None = None,
        selector: Selector | None = None,
        prompt_config: PromptConfig | None = None,
        plan_id: str | None = None,
        output_dir: str | Path | None = None,
    ) -> EpisodePlan:
        """Freeze demonstration selections independently of reference labels."""
        clean_queries, _ = split_queries_and_labels(queries)
        override_map = demo_ids_by_query or {}
        episodes: list[Episode] = []
        for q in clean_queries:
            ep = self.pipeline.prepare(
                query=q,
                k=k,
                seed=seed,
                demo_ids=override_map.get(q.id),
                selector=selector or self.selector,
                prompt_config=prompt_config or self.prompt_config,
            )
            episodes.append(ep)

        pid = plan_id or fingerprint(
            {
                "bank_version": self.bank.version,
                "k": k,
                "seed": seed,
                "episodes": [e.episode_fingerprint for e in episodes],
            },
            prefix="plan_",
            length=16,
        )
        ep_plan = EpisodePlan(
            plan_id=pid,
            bank_ref=self.bank.ref,
            episodes=tuple(episodes),
            metadata={
                "k": k,
                "seed": seed,
                "selector": getattr(selector or self.selector, "name", "selector"),
                "created_at": _now_iso(),
            },
        )
        if output_dir is not None:
            out = ensure_dir(output_dir)
            write_json(out / "plan.json", ep_plan.to_dict())
        return ep_plan

    def evaluate(
        self,
        plan_or_queries: EpisodePlan | Sequence[Query | Sample | dict[str, Any]],
        *,
        labels: dict[str, ReferenceLabel] | None = None,
        k: int = 2,
        seed: int | None = 42,
        shots: Sequence[int] | None = None,
        seeds: Sequence[int] | None = None,
        backend: ModelBackend | None = None,
        scorer: Scorer | None = None,
        run_dir: str | Path | None = None,
        trace_mode: TraceMode = "off",
        trace_sample_rate: int = 10,
        resume: bool = True,
        retry_failed: bool = True,
        retry_uncertain: bool = False,
        dry_run: bool = False,
        config_snapshot: dict[str, Any] | None = None,
        reuse_saved_labels: bool = True,
    ) -> dict[str, Any]:
        """Evaluate a plan or sweep over shot counts and seeds."""
        active_backend = backend or self.backend
        active_scorer = scorer or self.scorer

        if not isinstance(plan_or_queries, EpisodePlan) and (shots is not None or seeds is not None):
            clean_queries, extracted_labels = split_queries_and_labels(plan_or_queries)
            merged_labels = {**extracted_labels, **(labels or {})}
            shot_list = list(shots) if shots is not None else [k]
            seed_list = list(seeds) if seeds is not None else [42 if seed is None else seed]
            if isinstance(self.selector, QuotaCompositeSelector):
                for shot in shot_list:
                    self.selector.validate_k(shot)
            base_dir = ensure_dir(run_dir) if run_dir is not None else None

            matrix_runs: list[dict[str, Any]] = []
            for s_k in shot_list:
                for s_seed in seed_list:
                    sub_name = f"k{s_k}_seed{s_seed}"
                    sub_dir = (base_dir / sub_name) if base_dir is not None else None
                    sub_plan = self.plan(clean_queries, k=s_k, seed=s_seed)
                    res = self.evaluate(
                        sub_plan,
                        labels=merged_labels,
                        backend=active_backend,
                        scorer=active_scorer,
                        run_dir=sub_dir,
                        trace_mode=trace_mode,
                        trace_sample_rate=trace_sample_rate,
                        resume=resume,
                        retry_failed=retry_failed,
                        retry_uncertain=retry_uncertain,
                        dry_run=dry_run,
                        config_snapshot=config_snapshot,
                        reuse_saved_labels=reuse_saved_labels,
                    )
                    matrix_runs.append(
                        {
                            "name": sub_name,
                            "k": s_k,
                            "seed": s_seed,
                            "run_dir": res["run_dir"],
                            "judge_status": res["manifest"]["judge_status"],
                            "coverage": res["manifest"]["coverage"],
                            "accuracy": res["report"].accuracy if res["report"] else None,
                            "mean_score": res["report"].mean_score if res["report"] else None,
                            "result": res,
                        }
                    )

            summary = {
                "sweep": True,
                "shots": shot_list,
                "seeds": seed_list,
                "runs": [
                    {k2: v2 for k2, v2 in r.items() if k2 != "result"} for r in matrix_runs
                ],
                "results": [r["result"] for r in matrix_runs],
                "run_dir": str(base_dir.resolve()) if base_dir else None,
            }
            if base_dir is not None and not dry_run:
                write_json(base_dir / "sweep_summary.json", {k2: v2 for k2, v2 in summary.items() if k2 != "results"})
            return summary

        if isinstance(plan_or_queries, EpisodePlan):
            ep_plan = plan_or_queries
            merged_labels = dict(labels or {})
        else:
            clean_queries, extracted_labels = split_queries_and_labels(plan_or_queries)
            merged_labels = {**extracted_labels, **(labels or {})}
            ep_plan = self.plan(clean_queries, k=k, seed=seed)

        out_dir = ensure_dir(run_dir) if run_dir is not None else None
        if out_dir and dry_run and any((out_dir / name).exists() for name in (
            "run_manifest.json", "plan.json", "predictions.jsonl", "dry_run_preview.json"
        )):
            out_dir = ensure_dir(out_dir / ".previews" / fingerprint(
                [ep_plan.plan_id, _now_iso()], prefix="preview_"
            ))
        if any(k != ref.query_id for k, ref in merged_labels.items()):
            raise ConfigError("Reference label IDs do not match their keys.")
        if reuse_saved_labels and out_dir and not merged_labels and (out_dir / "plan.json").exists():
            saved = EpisodePlan.from_dict(read_json(out_dir / "plan.json"))
            if saved.plan_id == ep_plan.plan_id and [
                (e.query.id, e.episode_fingerprint) for e in saved.episodes
            ] == [(e.query.id, e.episode_fingerprint) for e in ep_plan.episodes]:
                merged_labels = _load_labels(out_dir / "labels.json")

        if not dry_run and out_dir and (out_dir / "trajectories.jsonl").exists():
            raise ConfigError("Choose a separate output directory for a non-agentic run.")
        preds = self.runner.execute(
            ep_plan,
            active_backend,
            run_dir=out_dir,
            trace_mode=trace_mode,
            trace_sample_rate=trace_sample_rate,
            resume=resume,
            retry_failed=retry_failed,
            retry_uncertain=retry_uncertain,
            dry_run=dry_run,
            persist_results=False,
        )

        return self._finish_run(
            ep_plan, preds, merged_labels, active_backend, active_scorer, out_dir,
            trace_mode=trace_mode, dry_run=dry_run, config_snapshot=config_snapshot,
        )

    def _finish_run(
        self,
        ep_plan: EpisodePlan,
        preds: list[PredictionRecord],
        merged_labels: dict[str, ReferenceLabel],
        active_backend: ModelBackend,
        active_scorer: Scorer,
        out_dir: Path | None,
        *,
        trace_mode: TraceMode = "off",
        dry_run: bool = False,
        config_snapshot: dict[str, Any] | None = None,
        trajectories: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Score and persist already executed requests from either evaluation path."""
        report: EvalReport | None = None
        if not dry_run and merged_labels:
            report = score_predictions(
                run_id=ep_plan.plan_id,
                episodes=ep_plan.episodes,
                predictions=preds,
                labels=merged_labels,
                scorer=active_scorer,
            )

        manifest = {
            "run_id": ep_plan.plan_id,
            "timestamp": _now_iso(),
            "bank_ref": ep_plan.bank_ref.to_dict(),
            "backend": getattr(active_backend, "name", active_backend.__class__.__name__),
            "model": getattr(active_backend, "model_name", "unknown"),
            "scorer": getattr(active_scorer, "name", active_scorer.__class__.__name__),
            "trace_mode": trace_mode,
            "dry_run": dry_run,
            "episode_count": len(ep_plan.episodes),
            "prediction_count": len(preds),
            "inference_fingerprint": fingerprint(
                [p.inference_fingerprint for p in preds], prefix="run_", length=40
            ) if not dry_run else None,
            "judge_status": report.judge_status if report else "skipped",
            "coverage": sum(p.status == "ok" for p in preds) / len(ep_plan.episodes)
            if ep_plan.episodes else 0.0,
            "accuracy": report.accuracy if report else None,
            "config": redact_secrets(config_snapshot) if config_snapshot else None,
        }
        if trajectories is not None:
            calls = [c for row in trajectories for c in row["calls"]]
            manifest["agentic"] = {
                "trajectory_fingerprint": fingerprint(
                    [fingerprint(row, length=40) for row in trajectories], prefix="traj_", length=40
                ),
                "model_calls": len(calls),
                "calls_by_role": {
                    role: sum(c["role"] == role for c in calls)
                    for role in ("planner", "feedback", "predict")
                },
                "estimated_input_tokens": sum(c["estimated_input_tokens"] for c in calls),
                "truncated": sum(row["truncated"] for row in trajectories),
                "terminations": dict(Counter(row["termination"] for row in trajectories)),
            }
        if out_dir is not None:
            manifest_path = out_dir / "run_manifest.json"
            if not dry_run:
                if manifest_path.exists() and (out_dir / "predictions.jsonl").exists():
                    prior = read_json(manifest_path)
                    if (
                        prior.get("inference_fingerprint") != manifest["inference_fingerprint"]
                        or prior.get("agentic") != manifest.get("agentic")
                    ):
                        archived = archive_results(manifest_path, (
                            out_dir / name for name in (
                                "plan.json", "predictions.jsonl", "labels.json", "eval_report.json",
                                "trajectories.jsonl",
                            )
                        ))
                        manifest["previous_run_dir"] = str(archived.resolve())
                write_json(manifest_path, {"state": "publishing"})
                write_json(out_dir / "plan.json", ep_plan.to_dict())
                save_predictions(out_dir / "predictions.jsonl", preds)
                _save_labels(out_dir / "labels.json", merged_labels)
                if trajectories is not None:
                    write_jsonl(out_dir / "trajectories.jsonl", trajectories)
                if report is not None:
                    write_json(out_dir / "eval_report.json", report.to_dict())
                elif (out_dir / "eval_report.json").exists():
                    write_json(out_dir / "eval_report.json", {"judge_status": "skipped"})
            if not dry_run or not manifest_path.exists():
                write_json(manifest_path, manifest)

        return {
            "plan": ep_plan,
            "predictions": preds,
            "report": report,
            "manifest": manifest,
            "run_dir": str(out_dir.resolve()) if out_dir else None,
        }

    def replay(
        self,
        plan_or_run_dir: EpisodePlan | str | Path,
        *,
        backend: ModelBackend | None = None,
        labels: dict[str, ReferenceLabel] | None = None,
        scorer: Scorer | None = None,
        output_dir: str | Path | None = None,
        trace_mode: TraceMode = "off",
        resume: bool = True,
        dry_run: bool = False,
        retry_uncertain: bool = False,
    ) -> dict[str, Any]:
        """Run a saved plan without repeating selection."""
        src_labels: dict[str, ReferenceLabel] = {}
        if isinstance(plan_or_run_dir, EpisodePlan):
            ep_plan = plan_or_run_dir
        else:
            p = _resolve_plan_path(plan_or_run_dir)
            if not p.exists():
                raise FileNotFoundError(f"Plan file not found for replay: {p}")
            ep_plan = EpisodePlan.from_dict(read_json(p))
            lbl_path = plan_labels_path(p)
            if lbl_path.exists():
                src_labels = _load_labels(lbl_path)

        merged_labels = {**src_labels, **(labels or {})}
        return self.evaluate(
            ep_plan,
            labels=merged_labels,
            backend=backend or self.backend,
            scorer=scorer or self.scorer,
            run_dir=output_dir,
            trace_mode=trace_mode,
            resume=resume,
            retry_uncertain=retry_uncertain,
            dry_run=dry_run,
        )

    @staticmethod
    def rescore(
        run_dir: str | Path,
        *,
        scorer: Scorer | str | dict[str, Any] | None = None,
        labels: dict[str, ReferenceLabel] | None = None,
        output_file: str | Path | None = None,
    ) -> EvalReport:
        """Score saved predictions without running inference."""
        rdir = Path(run_dir)
        plan_path = rdir / "plan.json"
        pred_path = rdir / "predictions.jsonl"
        lbl_path = rdir / "labels.json"
        if not plan_path.exists() or not pred_path.exists():
            raise FileNotFoundError(f"Run directory {rdir} must contain plan.json and predictions.jsonl.")
        ep_plan = EpisodePlan.from_dict(read_json(plan_path))
        preds = load_predictions(pred_path)
        manifest_path = rdir / "run_manifest.json"
        if manifest_path.exists():
            saved = read_json(manifest_path)
            if saved.get("state") == "publishing" or saved.get("run_id") != ep_plan.plan_id:
                raise StalePredictionError("Run is incomplete or the plan does not match its manifest.")
            actual = fingerprint([p.inference_fingerprint for p in preds], prefix="run_", length=40)
            if saved.get("inference_fingerprint") not in (None, actual):
                raise StalePredictionError("Predictions do not match the recorded inference run.")
        merged_labels = {**_load_labels(lbl_path), **(labels or {})}
        active_scorer = build_scorer_from_config(scorer)
        report = score_predictions(
            run_id=ep_plan.plan_id,
            episodes=ep_plan.episodes,
            predictions=preds,
            labels=merged_labels,
            scorer=active_scorer,
            strict_fingerprint=True,
        )
        target = Path(output_file) if output_file else rdir / f"rescore_{active_scorer.name}.json"
        write_json(target, report.to_dict())
        return report

    def explain(
        self,
        plan: EpisodePlan,
        *,
        labels: dict[str, ReferenceLabel] | None = None,
        probes: Sequence[str] = DEFAULT_PROBES,
        backend: ModelBackend | None = None,
        scorer: Scorer | None = None,
        output_dir: str | Path | None = None,
        dry_run: bool = False,
        max_requests: int | None = None,
        retry_uncertain: bool = False,
        thumbnails: bool = False,
    ) -> dict[str, Any]:
        """Compare the same queries before and after controlled demonstration edits."""
        return explain_plan(
            self, plan, labels=labels, probes=probes, backend=backend, scorer=scorer,
            output_dir=output_dir, dry_run=dry_run, max_requests=max_requests,
            retry_uncertain=retry_uncertain, thumbnails=thumbnails,
        )

    def diagnose(
        self,
        baseline_plan: EpisodePlan,
        *,
        labels: dict[str, ReferenceLabel],
        perturbations: Sequence[str] = (
            "shuffle_order",
            "swap_images",
            "swap_answers",
            "drop_demo_images",
        ),
        backend: ModelBackend | None = None,
        scorer: Scorer | None = None,
        seed: int = 42,
        output_dir: str | Path | None = None,
        trace_mode: TraceMode = "off",
    ) -> dict[str, Any]:
        """Compare each variant with its baseline by query ID."""
        out_root = ensure_dir(output_dir) if output_dir is not None else None
        base_dir = (out_root / "baseline") if out_root is not None else None
        base_res = self.replay(
            baseline_plan,
            backend=backend or self.backend,
            labels=labels,
            scorer=scorer or self.scorer,
            output_dir=base_dir,
            trace_mode=trace_mode,
            resume=True,
        )
        base_report: EvalReport = base_res["report"]

        comparisons: dict[str, Any] = {}
        variant_plans: dict[str, EpisodePlan] = {}
        bank_demos = self.bank.all()

        for pert in perturbations:
            var_plan = build_diagnostic_plan(
                baseline_plan,
                pert,
                seed=seed,
                fallback_bank_demos=bank_demos,
            )
            variant_plans[pert] = var_plan
            var_dir = (out_root / f"variant_{pert}") if out_root is not None else None
            var_res = self.replay(
                var_plan,
                backend=backend or self.backend,
                labels=labels,
                scorer=scorer or self.scorer,
                output_dir=var_dir,
                trace_mode=trace_mode,
                resume=True,
            )
            comparisons[pert] = compare_paired_reports(
                base_report,
                var_res["report"],
                variant_name=pert,
            )

        summary = {
            "baseline_plan_id": baseline_plan.plan_id,
            "baseline_accuracy": base_report.accuracy,
            "baseline_mean_score": base_report.mean_score,
            "variants": comparisons,
        }
        if out_root is not None:
            write_json(out_root / "diagnosis_report.json", summary)
        return {
            "summary": summary,
            "baseline": base_res,
            "variant_plans": variant_plans,
            "output_dir": str(out_root.resolve()) if out_root else None,
        }

    def export(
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
        """Pass eval_queries to exclude shared media and documents from training."""
        gen = SFTDataGenerator(
            bank=self.bank,
            selector=self.selector,
            prompt_config=self.prompt_config,
            renderer=self.renderer,
        )
        return gen.generate(
            train_samples,
            k=k,
            seed=seed,
            mixture=mixture,
            supervision=supervision,
            formats=formats,
            output_dir=output_dir,
            eval_queries=eval_queries,
            eval_exclude_ids=eval_exclude_ids,
            eval_exclude_group_ids=eval_exclude_group_ids,
            max_samples=max_samples,
        )

    @classmethod
    def from_config(
        cls,
        config_or_path: dict[str, Any] | str | Path,
    ) -> tuple[Session, dict[str, Any]]:
        """Build a session and return its resolved recipe."""
        cfg = (
            load_config(config_or_path)
            if isinstance(config_or_path, (str, Path))
            else dict(config_or_path)
        )
        base_dir = Path(cfg["_config_dir"]) if cfg.get("_config_dir") else None

        bank_cfg = cfg.get("bank")
        if not bank_cfg:
            raise ConfigError("Config must specify a `bank` section.")

        if isinstance(bank_cfg, dict) and bank_cfg.get("load_path"):
            if set(bank_cfg) - {"name", "load_path"}:
                raise ConfigError("A saved bank cannot be combined with sampling settings.")
            bank = DemoBank.load(resolve_config_path(bank_cfg["load_path"], cfg))
        elif isinstance(bank_cfg, dict) and (bank_cfg.get("sources") or bank_cfg.get("path")):
            spec = BankSpec.from_dict(bank_cfg)
            bank, _ = DemoBank.build_and_open(spec, base_dir=base_dir)
        else:
            raise ConfigError("`bank` section must provide `sources`, `path`, or `load_path`.")

        selector = build_selector_from_config(cfg.get("selector"))
        backend = build_backend_from_config(cfg.get("backend"))
        eval_cfg = cfg.get("evaluation") or {}
        scorer = build_scorer_from_config(eval_cfg.get("scorer", cfg.get("scorer")))
        prompt_cfg = PromptConfig.from_dict(cfg.get("prompt"))

        session = cls(
            bank=bank,
            selector=selector,
            backend=backend,
            scorer=scorer,
            prompt_config=prompt_cfg,
        )
        return session, cfg


def load_queries_from_config(cfg: dict[str, Any]) -> tuple[list[Query], dict[str, ReferenceLabel]]:
    """Load queries and keep reference labels separate."""
    q_cfg = cfg.get("queries")
    if not q_cfg:
        return [], {}
    if isinstance(q_cfg, str):
        p = resolve_config_path(q_cfg, cfg)
        samples = JsonlDataSource(p).load()
        return split_queries_and_labels(samples)
    if isinstance(q_cfg, dict):
        p = resolve_config_path(q_cfg["path"], cfg)
        samples = JsonlDataSource(p, name=q_cfg.get("name", "queries")).load(
            split=q_cfg.get("split"),
            subset=q_cfg.get("subset"),
            ids=q_cfg.get("ids"),
        )
        return split_queries_and_labels(samples)
    if isinstance(q_cfg, list):
        return split_queries_and_labels(q_cfg)
    raise ConfigError(f"Unsupported `queries` config type: {type(q_cfg)}")


def load_train_samples_from_config(cfg: dict[str, Any]) -> list[Sample]:
    """Load the training pool for SFT export."""
    t_cfg = cfg.get("train_pool") or cfg.get("training", {}).get("train_pool")
    if not t_cfg:
        raise ConfigError("SFT config must specify `train_pool` (separate from evaluation queries).")
    if isinstance(t_cfg, str):
        return JsonlDataSource(resolve_config_path(t_cfg, cfg), name="train_pool").load()
    if isinstance(t_cfg, dict):
        p = resolve_config_path(t_cfg["path"], cfg)
        return JsonlDataSource(p, name=t_cfg.get("name", "train_pool")).load(
            split=t_cfg.get("split"),
            subset=t_cfg.get("subset"),
            ids=t_cfg.get("ids"),
        )
    raise ConfigError(f"Unsupported `train_pool` config type: {type(t_cfg)}")
