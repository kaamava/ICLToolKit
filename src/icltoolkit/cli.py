from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .backends import build_backend_from_config
from .core.config import load_config
from .core.types import BankSpec
from .data.bank import DemoBank
from .diagnosis import DEFAULT_PROBES, PROBES
from .services.session import (
    Session,
    load_queries_from_config,
    load_train_samples_from_config,
)
from .training.generator import validate_sft_export


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _cmd_run(args: argparse.Namespace) -> int:
    session, cfg = Session.from_config(args.config)
    queries, labels = load_queries_from_config(cfg)
    eval_cfg = cfg.get("evaluation") or {}
    trace_cfg = eval_cfg.get("trace") or {}
    trace_mode = args.trace_mode or trace_cfg.get("mode", "off")
    trace_sample_rate = int(trace_cfg.get("sample_rate", 10))

    shots = args.shots if args.shots is not None or args.k is not None else eval_cfg.get("shots")
    seeds = args.seeds if args.seeds is not None or args.seed is not None else eval_cfg.get("seeds")
    k = int(args.k if args.k is not None else eval_cfg.get("k", cfg.get("k", 2)))
    seed = int(args.seed if args.seed is not None else eval_cfg.get("seed", cfg.get("seed", 42)))

    run_dir = args.output_dir or eval_cfg.get("output_dir") or cfg.get("output_dir")
    if run_dir is not None:
        run_dir = Path(run_dir).expanduser().resolve()

    res = session.evaluate(
        queries,
        labels=labels,
        k=k,
        seed=seed,
        shots=shots,
        seeds=seeds,
        run_dir=run_dir,
        trace_mode=trace_mode,
        trace_sample_rate=trace_sample_rate,
        resume=not args.no_resume,
        retry_failed=not args.no_retry_failed,
        retry_uncertain=bool(args.retry_uncertain),
        dry_run=bool(args.dry_run),
        config_snapshot=cfg,
    )
    if res.get("sweep"):
        _print_json(
            {
                "sweep": True,
                "shots": res["shots"],
                "seeds": res["seeds"],
                "run_dir": res["run_dir"],
                "runs": res["runs"],
            }
        )
    else:
        report = res["report"]
        _print_json(
            {
                "run_id": res["plan"].plan_id,
                "bank_version": session.bank.version,
                "dry_run": bool(args.dry_run),
                "run_dir": res["run_dir"],
                "episode_count": len(res["plan"].episodes),
                "coverage": res["manifest"]["coverage"],
                "prediction_count": len(res["predictions"]),
                "scorer": report.scorer_name if report else None,
                "correct": report.correct if report else None,
                "scored": report.scored if report else None,
                "accuracy": report.accuracy if report else None,
                "mean_score": report.mean_score if report else None,
                "judge_status": report.judge_status if report else None,
            }
        )
    return 0


def _cmd_bank_build(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    bank_cfg = dict(cfg.get("bank") or {k: v for k, v in cfg.items() if not k.startswith("_")})
    if args.output_dir:
        bank_cfg["output_dir"] = args.output_dir
    if args.num_workers is not None:
        bank_cfg["num_workers"] = args.num_workers
    if bank_cfg.get("output_dir"):
        bank_cfg["output_dir"] = str(Path(bank_cfg["output_dir"]).expanduser().resolve())
    spec = BankSpec.from_dict(bank_cfg)
    base_dir = Path(cfg["_config_dir"]) if cfg.get("_config_dir") else None
    ref = DemoBank.build(spec, base_dir=base_dir)
    _print_json(ref.to_dict())
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from .ui.server import UIController, serve_ui

    controller = UIController.for_demo(
        text_only=bool(args.text),
        config_path=args.config,
        plan_path=args.plan,
    )
    if args.dump_state:
        _print_json(controller.get_state())
        return 0
    serve_ui(
        controller,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )
    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    from .ui.server import UIController, serve_ui

    controller = UIController.for_view(args.path)
    if args.dump_state:
        _print_json(controller.get_state())
        return 0
    serve_ui(
        controller,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    if args.config:
        session, cfg = Session.from_config(args.config)
        backend = session.backend
        scorer = session.scorer
    else:
        backend_cfg: dict[str, Any] = {"type": args.backend}
        if args.model:
            backend_cfg["model" if args.backend in ("openai_compat", "openai") else "model_name"] = args.model
        if args.base_url:
            backend_cfg["base_url"] = args.base_url
        if args.strategy and args.backend == "mock":
            backend_cfg["strategy"] = args.strategy
        backend = build_backend_from_config(backend_cfg)
        scorer = args.scorer
        # Replay uses the demos frozen in the plan.
        bank = DemoBank.from_records([], name="replay_bank")
        session = Session(bank=bank, backend=backend, scorer=scorer)

    res = session.replay(
        args.plan_or_run,
        backend=backend,
        scorer=session.scorer,
        output_dir=args.output_dir,
        retry_uncertain=bool(args.retry_uncertain),
        dry_run=bool(args.dry_run),
    )
    report = res["report"]
    _print_json(
        {
            "run_id": res["plan"].plan_id,
            "run_dir": res["run_dir"],
            "dry_run": bool(args.dry_run),
            "prediction_count": len(res["predictions"]),
            "coverage": res["manifest"]["coverage"],
            "judge_status": res["manifest"]["judge_status"],
            "accuracy": report.accuracy if report else None,
            "correct": report.correct if report else None,
            "scored": report.scored if report else None,
        }
    )
    return 0


def _cmd_rescore(args: argparse.Namespace) -> int:
    report = Session.rescore(
        args.run_dir,
        scorer=args.scorer,
        output_file=args.output_file,
    )
    _print_json(report.to_dict())
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    session, cfg = Session.from_config(args.config)
    train_samples = load_train_samples_from_config(cfg)
    sft_cfg = cfg.get("training") or cfg.get("sft") or {}
    eval_queries, _ = load_queries_from_config(cfg)
    eval_exclude_ids = list(sft_cfg.get("eval_exclude_ids") or ()) + [q.id for q in eval_queries]
    eval_exclude_groups = list(sft_cfg.get("eval_exclude_group_ids") or ()) + [
        q.effective_group_id for q in eval_queries
    ]

    out_dir = args.output_dir or sft_cfg.get("output_dir") or "runs/sft_export"
    out_dir = Path(out_dir).expanduser().resolve()

    manifest = session.export(
        train_samples,
        k=int(sft_cfg.get("k", cfg.get("k", 2))),
        seed=int(sft_cfg.get("seed", cfg.get("seed", 42))),
        mixture=sft_cfg.get("mixture"),
        supervision=sft_cfg.get("supervision", "query_only"),
        formats=tuple(sft_cfg.get("formats", ("jsonl", "llamafactory_sharegpt"))),
        output_dir=out_dir,
        eval_exclude_ids=eval_exclude_ids,
        eval_exclude_group_ids=eval_exclude_groups,
        eval_queries=eval_queries,
        max_samples=sft_cfg.get("max_samples"),
    )

    validations: dict[str, Any] = {}
    if args.validate:
        for fmt, info in manifest["exports"].items():
            validations[fmt] = validate_sft_export(
                info["path"],
                export_format=fmt,
                expected_supervision=manifest["supervision"],
                eval_exclude_ids=eval_exclude_ids,
            )
        manifest["validations"] = validations

    _print_json(manifest)
    return 0 if all(v["valid"] for v in validations.values()) else 1


def _cmd_steer(args: argparse.Namespace) -> int:
    from .steering.runner import run_steering

    result = run_steering(
        load_config(args.config), method=args.method, layers=args.layers, strength=args.strength,
        limit=args.limit, output_dir=args.output_dir, dry_run=args.dry_run,
    )
    _print_json(result)
    return int(any(run["coverage"] < 1 for run in result.get("runs", {}).values()))


def _cmd_agent(args: argparse.Namespace) -> int:
    from .agentic import AgenticICLEnv
    from .core.exceptions import ConfigError

    cfg = load_config(args.config)
    queries, labels = load_queries_from_config(cfg)
    if args.limit is not None:
        if args.limit < 1:
            raise ConfigError("--limit must be positive.")
        queries = queries[:args.limit]
        labels = {q.id: labels[q.id] for q in queries if q.id in labels}
    env = AgenticICLEnv.from_config(cfg)
    output = args.output_dir or cfg.get("evaluation", {}).get("output_dir", "runs/agentic")
    result = env.evaluate(
        queries, labels=labels, run_dir=output, dry_run=args.dry_run,
        max_requests=args.max_requests, retry_uncertain=args.retry_uncertain,
    )
    if args.dry_run:
        _print_json(result)
        return 0
    manifest = result["manifest"]
    _print_json({
        "run_dir": result["run_dir"],
        "episode_count": manifest["episode_count"],
        "accuracy": manifest["accuracy"],
        "coverage": manifest["coverage"],
        "judge_status": manifest["judge_status"],
        **manifest["agentic"],
    })
    return int(manifest["coverage"] < 1 or any(
        reason not in ("stop", "max_steps", "max_model_calls", "max_tokens")
        for reason in manifest["agentic"]["terminations"]
    ))


def _cmd_explain(args: argparse.Namespace) -> int:
    session, cfg = Session.from_config(args.config)
    queries, labels = load_queries_from_config(cfg)
    options = cfg.get("explanation") or {}
    defaults = {**cfg, **(cfg.get("evaluation") or {}), **(cfg.get("diagnosis") or {}), **options}
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive.")
        queries = queries[:args.limit]
    plan = session.plan(
        queries,
        k=int(args.k if args.k is not None else defaults.get("k", 2)),
        seed=int(args.seed if args.seed is not None else defaults.get("seed", 42)),
    )
    dest = Path(args.output_dir or options.get("output_dir", "runs/explain")).expanduser().resolve()
    report = session.explain(
        plan, labels=labels, probes=args.probes or options.get("probes", DEFAULT_PROBES),
        max_requests=args.max_requests if args.max_requests is not None else options.get("max_requests"),
        output_dir=dest, dry_run=args.dry_run, retry_uncertain=args.retry_uncertain,
        thumbnails=args.thumbnails,
    )
    if not args.dry_run:
        report["interventions"] = [
            {k: v for k, v in group.items() if k != "rows"} for group in report["interventions"]
        ]
        report["report"] = str(dest / "explanation.json")
        report["html"] = str(dest / "explanation.html")
    _print_json(report)
    if args.dry_run:
        return 0
    return int(report["baseline_ok"] != report["queries"] or any(g["failed"] for g in report["interventions"]))


def _cmd_diagnose(args: argparse.Namespace) -> int:
    session, cfg = Session.from_config(args.config)
    queries, labels = load_queries_from_config(cfg)
    diag_cfg = cfg.get("diagnosis") or {}
    eval_cfg = cfg.get("evaluation") or {}
    k = int(diag_cfg.get("k", eval_cfg.get("k", cfg.get("k", 2))))
    seed = int(diag_cfg.get("seed", eval_cfg.get("seed", cfg.get("seed", 42))))
    perturbations = tuple(
        diag_cfg.get(
            "perturbations",
            ("shuffle_order", "swap_images", "swap_answers", "drop_demo_images"),
        )
    )
    out_dir = args.output_dir or diag_cfg.get("output_dir") or "runs/diagnose"
    out_dir = Path(out_dir).expanduser().resolve()

    baseline_plan = session.plan(queries, k=k, seed=seed)
    res = session.diagnose(
        baseline_plan,
        labels=labels,
        perturbations=perturbations,
        seed=seed,
        output_dir=out_dir,
    )
    _print_json(res["summary"])
    return 0


def _cmd_vlmeval(args: argparse.Namespace) -> int:
    from .integrations.vlmevalkit import discover_vlmevalkit

    disc = discover_vlmevalkit()
    if args.vlmeval_cmd == "status":
        _print_json(
            {
                "available": disc.available,
                "baseline_commit": disc.baseline_commit,
                "model_count": len(disc.models),
                "dataset_count": len(disc.datasets),
                "error": disc.error,
            }
        )
        return 0
    if args.vlmeval_cmd == "list-models":
        _print_json({"available": disc.available, "models": list(disc.models), "error": disc.error})
        return 0
    if args.vlmeval_cmd == "list-datasets":
        _print_json(
            {
                "available": disc.available,
                "datasets": list(disc.datasets),
                "error": disc.error,
            }
        )
        return 0
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="icl",
        description="ICLToolKit: Multimodal & Text In-Context Learning Toolbox",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Build bank, select demos, infer, and evaluate from a YAML recipe.")
    p_run.add_argument("config", help="Path to YAML recipe file.")
    p_run.add_argument("--output-dir", "-o", default=None, help="Directory to save run artifacts.")
    shot_group = p_run.add_mutually_exclusive_group()
    seed_group = p_run.add_mutually_exclusive_group()
    shot_group.add_argument("--k", type=int, default=None, help="Override shot count.")
    seed_group.add_argument("--seed", type=int, default=None, help="Override seed.")
    shot_group.add_argument("--shots", type=int, nargs="+", default=None, help="Run multi-shot sweep (e.g. --shots 0 2).")
    seed_group.add_argument("--seeds", type=int, nargs="+", default=None, help="Run multi-seed sweep.")
    p_run.add_argument("--trace-mode", choices=["off", "summary", "sample", "full"], default=None)
    p_run.add_argument("--dry-run", action="store_true", help="Plan and validate prompts without calling model.")
    p_run.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint predictions.")
    p_run.add_argument("--no-retry-failed", action="store_true", help="Do not retry previously failed items.")
    p_run.add_argument("--retry-uncertain", action="store_true", help="Explicitly retry uncertain timeout items.")
    p_run.set_defaults(func=_cmd_run)

    p_bank = sub.add_parser("bank", help="Demonstration bank management commands.")
    bank_sub = p_bank.add_subparsers(dest="bank_cmd", required=True)
    p_bb = bank_sub.add_parser("build", help="Build a deterministic DemoBank from a YAML config.")
    p_bb.add_argument("config", help="Path to bank YAML config.")
    p_bb.add_argument("--output-dir", "-o", default=None, help="Directory to write bank.jsonl and manifest.json.")
    p_bb.add_argument("--num-workers", type=int, default=None, help="Override worker count.")
    p_bb.set_defaults(func=_cmd_bank_build)

    p_demo = sub.add_parser("demo", help="Launch interactive Episode inspector & editor with sample or custom data.")
    p_demo.add_argument("--text", action="store_true", help="Use pure-text bundled sample (no vision deps).")
    p_demo.add_argument("--config", default=None, help="Optional YAML recipe to inspect.")
    p_demo.add_argument("--plan", default=None, help="Optional saved EpisodePlan JSON to reopen.")
    p_demo.add_argument("--host", default="127.0.0.1")
    p_demo.add_argument("--port", type=int, default=8765)
    p_demo.add_argument("--no-browser", action="store_true", help="Do not auto-open web browser.")
    p_demo.add_argument("--dump-state", action="store_true", help="Print initial inspector JSON state and exit.")
    p_demo.set_defaults(func=_cmd_demo)

    p_view = sub.add_parser("view", help="Inspect a saved evaluation run directory or EpisodePlan JSON.")
    p_view.add_argument("path", help="Path to saved run directory or plan JSON file.")
    p_view.add_argument("--host", default="127.0.0.1")
    p_view.add_argument("--port", type=int, default=8766)
    p_view.add_argument("--no-browser", action="store_true")
    p_view.add_argument("--dump-state", action="store_true")
    p_view.set_defaults(func=_cmd_view)

    p_rep = sub.add_parser("replay", help="Replay a saved plan/run on another model WITHOUT re-selecting demos.")
    p_rep.add_argument("plan_or_run", help="Path to plan.json or previous run directory.")
    p_rep.add_argument("--config", default=None, help="Optional YAML config specifying backend & scorer.")
    p_rep.add_argument("--backend", default="mock", help="Backend type (mock, openai_compat).")
    p_rep.add_argument("--model", default=None, help="Model name.")
    p_rep.add_argument("--base-url", default=None, help="OpenAI-compatible base URL.")
    p_rep.add_argument("--strategy", default="copy_first_demo", help="Mock backend strategy.")
    p_rep.add_argument("--scorer", default="exact_match", help="Scorer name.")
    p_rep.add_argument("--output-dir", "-o", default=None, help="Directory to save replayed run.")
    p_rep.add_argument("--dry-run", action="store_true")
    p_rep.add_argument("--retry-uncertain", action="store_true", help="Explicitly retry uncertain requests.")
    p_rep.set_defaults(func=_cmd_replay)

    p_res = sub.add_parser("rescore", help="Re-score saved predictions with another scorer WITHOUT re-running inference.")
    p_res.add_argument("run_dir", help="Run directory containing plan.json and predictions.jsonl.")
    p_res.add_argument("--scorer", default="exact_match", help="Scorer name (exact_match, normalized_em, mcq, vqa, token_f1).")
    p_res.add_argument("--output-file", "-o", default=None)
    p_res.set_defaults(func=_cmd_rescore)

    p_gen = sub.add_parser("generate", help="Generate SFT training data from an isolated training pool.")
    p_gen.add_argument("config", help="Path to SFT YAML recipe.")
    p_gen.add_argument("--output-dir", "-o", default=None)
    p_gen.add_argument("--validate", action="store_true", help="Read back and verify exported SFT files.")
    p_gen.set_defaults(func=_cmd_generate)

    steer = sub.add_parser("steer", help="Compare zero-shot, few-shot and steered generations.")
    steer.add_argument("config", help="Local decoder and steering recipe.")
    steer.add_argument("--method", choices=["task_vector", "icv", "mean_difference"])
    steer.add_argument("--layers", type=int, nargs="+", help="Zero-based decoder indices.")
    steer.add_argument("--strength", type=float)
    steer.add_argument("--limit", type=int)
    steer.add_argument("--output-dir", "-o")
    steer.add_argument("--dry-run", action="store_true", help="Validate inputs without loading weights.")
    steer.set_defaults(func=_cmd_steer)

    agent = sub.add_parser("agent", help="Select and revise demonstrations with a bounded policy.")
    agent.add_argument("config", help="YAML recipe for adaptive ICL.")
    agent.add_argument("--output-dir", "-o")
    agent.add_argument("--limit", type=int, help="Use only the first N queries.")
    agent.add_argument("--dry-run", action="store_true", help="Show call limits without inference.")
    agent.add_argument("--max-requests", type=int, help="Reject larger call budgets before inference.")
    agent.add_argument("--retry-uncertain", action="store_true")
    agent.set_defaults(func=_cmd_agent)

    explain = sub.add_parser("explain", help="Measure response changes under controlled demo interventions.")
    explain.add_argument("config", help="YAML recipe with bank, queries and backend.")
    explain.add_argument("--output-dir", "-o")
    explain.add_argument("--probes", nargs="+", choices=PROBES)
    explain.add_argument("--k", type=int)
    explain.add_argument("--seed", type=int)
    explain.add_argument("--limit", type=int, help="Use only the first N queries.")
    explain.add_argument("--dry-run", action="store_true", help="Count requests without model inference.")
    explain.add_argument("--max-requests", type=int, help="Reject larger plans before inference.")
    explain.add_argument("--retry-uncertain", action="store_true")
    explain.add_argument("--thumbnails", action="store_true", help="Embed local image previews in the HTML report.")
    explain.set_defaults(func=_cmd_explain)

    p_diag = sub.add_parser("diagnose", help="Run diagnostic perturbations and paired per-query comparisons.")
    p_diag.add_argument("config", help="Path to diagnose YAML recipe.")
    p_diag.add_argument("--output-dir", "-o", default=None)
    p_diag.set_defaults(func=_cmd_diagnose)

    p_vlm = sub.add_parser("vlmeval", help="Inspect optional VLMEvalKit discovery status.")
    vlm_sub = p_vlm.add_subparsers(dest="vlmeval_cmd", required=True)
    vlm_sub.add_parser("status", help="Show VLMEvalKit availability and baseline commit.").set_defaults(func=_cmd_vlmeval)
    vlm_sub.add_parser("list-models", help="List dynamically discovered VLMEvalKit models.").set_defaults(func=_cmd_vlmeval)
    vlm_sub.add_parser("list-datasets", help="List dynamically discovered VLMEvalKit datasets.").set_defaults(func=_cmd_vlmeval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
