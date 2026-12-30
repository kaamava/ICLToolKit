"""Compare a fitted vector with zero-shot and explicit few-shot prompts."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

from ..core.exceptions import ConfigError, DataLeakageError
from ..core.io import write_json
from ..core.types import ContentPart, Query
from ..services.session import Session, load_queries_from_config
from .backend import SteeringBackend
from .vector import resource_digests


def run_steering(
    config, *, method=None, layers=None, strength=None, limit=None, output_dir=None, dry_run=False
):
    backend_cfg = dict(config.get("backend", {}))
    if backend_cfg.pop("type", None) != "hf_steering" or "vector_path" in backend_cfg:
        raise ConfigError("Use an unsteered hf_steering backend to compare interventions.")
    if "strength" in backend_cfg or "preserve_norm" in backend_cfg:
        raise ConfigError("Set strength and preserve_norm in steering for comparison runs.")
    session, _ = Session.from_config({**config, "backend": None})
    queries, labels = load_queries_from_config(config)
    if not queries or (limit is not None and limit < 1):
        raise ConfigError("Provide queries and a positive limit.")
    queries = queries[:limit]
    labels = {q.id: labels[q.id] for q in queries if q.id in labels}
    cfg = dict(config.get("steering", {}))
    unknown = set(cfg) - {
        "method",
        "layers",
        "demo_ids",
        "site",
        "probe_text",
        "strength",
        "preserve_norm",
        "output_dir",
    }
    if unknown:
        raise ConfigError(f"Unknown steering settings: {sorted(unknown)}")
    method = method or cfg.get("method", "icv")
    if method not in ("icv", "task_vector", "mean_difference"):
        raise ConfigError("Choose icv, task_vector or mean_difference.")
    task = method == "task_vector"
    layers = cfg.get("layers") if layers is None else layers
    if layers is not None and (
        not isinstance(layers, (list, tuple))
        or not layers
        or any(type(i) is not int or i < 0 for i in layers)
        or len(set(layers)) != len(layers)
    ):
        raise ConfigError("Provide distinct nonnegative layer indices.")
    site = cfg.get("site", "block" if task else "mlp")
    if site not in ("block", "mlp") or (
        task and (not layers or len(layers) != 1 or site != "block")
    ):
        raise ConfigError("Task vectors require one decoder block. Pass --layers INDEX.")
    strength = cfg.get("strength", 1.0) if strength is None else strength
    preserve = cfg.get("preserve_norm", True)
    if (
        type(strength) not in (int, float)
        or not math.isfinite(strength)
        or type(preserve) is not bool
    ):
        raise ConfigError("Invalid strength or preserve_norm.")
    ids = cfg.get("demo_ids")
    if (
        not isinstance(ids, list)
        or not ids
        or any(not isinstance(i, str) for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ConfigError("Set steering.demo_ids to a nonempty list of distinct training IDs.")
    if set(ids) - set(session.bank.ids()):
        raise ConfigError("Unknown steering demo ID.")
    probe_text = cfg.get("probe_text", "?")
    probes = ()
    if task:
        if not isinstance(probe_text, str) or not probe_text.strip():
            raise ConfigError("Provide an independent probe_text.")
        if any(q.text.strip() == probe_text.strip() for q in queries):
            raise DataLeakageError("Choose a probe independent of the evaluation queries.")
        probes = (Query(id="steering_probe", parts=(ContentPart.from_text(probe_text),)),)
    support = [session.bank.get(i) for i in ids]
    if session.bank.view().resources.excluded_ids(queries).intersection(ids) or set(
        resource_digests(support)
    ).intersection(resource_digests(queries)):
        raise DataLeakageError("A selected training demonstration overlaps the evaluation set.")
    if not backend_cfg.get("vision") and any(q.has_images for q in [*queries, *support]):
        raise ConfigError("Use backend.vision for an image bank or query.")
    settings = {
        "method": method,
        "layers": layers,
        "site": site,
        "strength": strength,
        "preserve_norm": preserve,
        "demo_ids": ids,
        "queries": len(queries),
        "extraction_forwards": len(probes) if task else 2 * len(ids),
        "generation_requests": 3 * len(queries),
    }
    if dry_run:
        return {"dry_run": True, **settings}
    prompt = replace(session.prompt_config, presentation_order="as_selected")
    zero = session.plan(queries, k=0, prompt_config=prompt)
    few = session.plan(
        queries, k=len(ids), demo_ids_by_query={q.id: ids for q in queries}, prompt_config=prompt
    )
    if any(ep.demo_ids != tuple(ids) for ep in few.episodes):
        raise DataLeakageError("Selected demonstration IDs changed during filtering.")
    backend = SteeringBackend.from_pretrained(**backend_cfg)
    vector = backend.fit(
        session.bank,
        demo_ids=ids,
        method=method,
        layers=layers,
        site=site,
        probes=probes,
        prompt_config=prompt,
    )
    vector.check_queries(queries)
    steered = backend.with_vector(vector, strength=strength, preserve_norm=preserve)
    family = "steering_vlm" if backend.vision else "steering"
    out = (
        Path(output_dir or cfg.get("output_dir", f"runs/{family}/{method}")).expanduser().resolve()
    )
    vector_path = vector.save(out / "vector.npz")
    summary = {
        **settings,
        "layers": vector.layers,
        "vector": str(vector_path),
        "fingerprint": vector.fingerprint,
        "model": backend.model_name,
        "architecture": backend.architecture(),
        "runs": {},
    }
    first_full = summary["architecture"]["first_full_attention"]
    if task and first_full is not None and vector.layers[0] < first_full:
        summary["layer_note"] = (
            f"Layer {vector.layers[0]} precedes the first full-attention layer ({first_full}). "
            "Compare a later layer if the task intervention has little effect."
        )
    predictions, first_tokens = {}, {}
    for name, plan, active in (
        ("zero_shot", zero, backend),
        ("few_shot", few, backend),
        ("steered", zero, steered),
    ):
        run = session.evaluate(
            plan, backend=active, labels=labels, run_dir=out / name, reuse_saved_labels=False
        )
        manifest = run["manifest"]
        summary["runs"][name] = {
            key: manifest[key]
            for key in ("accuracy", "coverage", "judge_status", "inference_fingerprint")
        }
        first_tokens[name] = {
            r.query_id: r.extra_records["first_token"]
            for r in run["predictions"]
            if r.status == "ok" and (r.extra_records or {}).get("first_token")
        }
        predictions[name] = {
            r.query_id: r.prediction for r in run["predictions"] if r.status == "ok"
        }
    base, edited = predictions["zero_shot"], predictions["steered"]
    common = base.keys() & edited.keys()
    summary["compared"] = len(common)
    summary["changed"] = sum(base[q] != edited[q] for q in common)
    left, right = first_tokens["zero_shot"], first_tokens["steered"]
    paired = sorted(left.keys() & right.keys())
    summary["first_token"] = {
        "compared": len(paired),
        "top_id_changed": sum(left[q]["top_id"] != right[q]["top_id"] for q in paired),
        "mean_abs_top_probability_delta": (
            sum(abs(left[q]["top_probability"] - right[q]["top_probability"]) for q in paired)
            / len(paired)
            if paired
            else None
        ),
    }
    write_json(out / "summary.json", summary)
    return summary
