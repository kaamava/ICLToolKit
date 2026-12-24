from __future__ import annotations

import json
import mimetypes
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..backends.mock import MockBackend
from ..core.io import ensure_dir, read_json, write_json, write_jsonl
from ..core.types import (
    BankRef,
    DemoRecord,
    Episode,
    EpisodePlan,
    PredictionRecord,
    PromptConfig,
    ReferenceLabel,
)
from ..data.bank import DemoBank
from ..data.sources import JsonlDataSource
from ..evaluation.runner import load_predictions
from ..prompts.renderer import PromptRenderer
from ..retrieval.selectors import TextSimilaritySelector
from ..sample_data import get_sample_path
from ..services.pipeline import ICLPipeline
from ..services.session import Session, load_queries_from_config, plan_labels_path, split_queries_and_labels


def _load_static_html() -> str:
    html_path = Path(__file__).resolve().parent / "static" / "app.html"
    return html_path.read_text(encoding="utf-8")


class UIController:
    """Manage episode edits, previews, and predictions for the local inspector."""

    def __init__(
        self,
        *,
        mode: str,
        bank: DemoBank,
        plan: EpisodePlan,
        pipeline: ICLPipeline,
        predictions: list[PredictionRecord] | None = None,
        labels: dict[str, ReferenceLabel] | None = None,
        source_path: str | Path | None = None,
        default_save_path: str | Path | None = None,
    ) -> None:
        self.mode = mode
        self.bank = bank
        self.plan = plan
        self.snapshot_only = len(bank) != plan.bank_ref.size
        self.pipeline = pipeline
        self.renderer = PromptRenderer()
        self.source_path = str(Path(source_path).resolve()) if source_path else None
        self.default_save_path = (
            str(Path(default_save_path).resolve())
            if default_save_path
            else str(Path.cwd() / f"{plan.plan_id}_edited.json")
        )
        self.active_index = 0
        self._labels: dict[str, ReferenceLabel] = dict(labels or {})
        self._predictions_by_fp: dict[tuple[str, str, str], PredictionRecord] = {}
        self._any_prediction_by_ep: dict[str, PredictionRecord] = {}
        for rec in predictions or ():
            self._register_prediction(rec)
        self._allowed_media: set[str] = set()
        self._refresh_allowed_media()

    def _register_prediction(self, rec: PredictionRecord) -> None:
        self._predictions_by_fp[(rec.episode_id, rec.episode_fingerprint, rec.request_fingerprint)] = rec
        self._any_prediction_by_ep[rec.episode_id] = rec

    def _refresh_allowed_media(self) -> None:
        allowed: set[str] = set()
        for d in self.bank.all():
            for p in d.image_paths:
                allowed.add(str(Path(p).resolve()))
        for ep in self.plan.episodes:
            for p in ep.query.image_paths:
                allowed.add(str(Path(p).resolve()))
            for d in ep.demos:
                for p in d.image_paths:
                    allowed.add(str(Path(p).resolve()))
        self._allowed_media = allowed

    @property
    def active_episode(self) -> Episode:
        if not self.plan.episodes:
            raise ValueError("Plan contains no episodes.")
        return self.plan.episodes[self.active_index]

    def get_valid_prediction(self, episode: Episode) -> PredictionRecord | None:
        """Return only predictions matching the current episode and request."""
        key = (episode.episode_id, episode.episode_fingerprint, episode.request_fingerprint)
        return self._predictions_by_fp.get(key)

    def get_prediction_status(self, episode: Episode) -> dict[str, Any]:
        valid = self.get_valid_prediction(episode)
        if valid is not None:
            return {
                "status": "valid",
                "prediction": valid.to_dict(),
                "stale_reason": None,
            }
        old = self._any_prediction_by_ep.get(episode.episode_id)
        if old is not None:
            return {
                "status": "stale",
                "prediction": None,
                "stale_reason": (
                    f"Episode modified (current fingerprint {episode.episode_fingerprint} != "
                    f"previous prediction fingerprint {old.episode_fingerprint}). "
                    "Old prediction is invalidated and not applied to this version."
                ),
            }
        return {"status": "none", "prediction": None, "stale_reason": None}

    def is_allowed_media(self, path_str: str) -> Path | None:
        try:
            resolved = str(Path(path_str).resolve())
        except Exception:
            return None
        if resolved in self._allowed_media and Path(resolved).is_file():
            return Path(resolved)
        return None

    def get_state(self) -> dict[str, Any]:
        ep = self.active_episode
        rendered = self.pipeline.preview(ep, trace_mode="full")
        pred_info = self.get_prediction_status(ep)

        cand_rank_map = {c.demo_id: (c.rank, c.score, c.details) for c in ep.candidates}
        selected_set = set(ep.demo_ids)

        candidate_rows: list[dict[str, Any]] = []
        ordered_demos = list(self.bank.all())
        ordered_demos.sort(
            key=lambda d: (
                0 if d.id in cand_rank_map else 1,
                cand_rank_map[d.id][0] if d.id in cand_rank_map else 999999,
                d.id,
            )
        )
        for d in ordered_demos:
            rank, score, details = cand_rank_map.get(d.id, (None, None, {}))
            candidate_rows.append(
                {
                    "id": d.id,
                    "source": d.source,
                    "text": d.text,
                    "answer": d.answer,
                    "images": list(d.image_paths),
                    "rank": rank,
                    "score": score,
                    "details": details,
                    "selected": d.id in selected_set,
                }
            )

        ref = self._labels.get(ep.query.id)
        return {
            "mode": self.mode,
            "snapshot_only": self.snapshot_only,
            "prediction_backend": getattr(self.pipeline.backend, "name", "unconfigured"),
            "source_path": self.source_path,
            "default_save_path": self.default_save_path,
            "plan": {
                "plan_id": self.plan.plan_id,
                "version": self.plan.version,
                "parent_plan_id": self.plan.parent_plan_id,
                "bank_ref": self.plan.bank_ref.to_dict(),
                "episode_count": len(self.plan.episodes),
            },
            "episodes_summary": [
                {
                    "index": idx,
                    "episode_id": e.episode_id,
                    "query_id": e.query.id,
                    "version": e.version,
                    "actual_k": e.actual_k,
                    "demo_ids": list(e.demo_ids),
                    "prediction_status": self.get_prediction_status(e)["status"],
                }
                for idx, e in enumerate(self.plan.episodes)
            ],
            "active_index": self.active_index,
            "active_episode": {
                "episode_id": ep.episode_id,
                "version": ep.version,
                "episode_fingerprint": ep.episode_fingerprint,
                "request_fingerprint": ep.request_fingerprint,
                "parent_fingerprint": ep.parent_fingerprint,
                "selector_name": ep.selector_name,
                "requested_k": ep.requested_k,
                "actual_k": ep.actual_k,
                "shortfall": ep.shortfall,
                "seed": ep.seed,
                "query": {
                    "id": ep.query.id,
                    "text": ep.query.text,
                    "images": list(ep.query.image_paths),
                    "task_type": ep.query.task_type,
                    "choices": dict(ep.query.choices),
                },
                "reference_answer": ref.answer if ref else None,
                "demos": [
                    {
                        "id": d.id,
                        "source": d.source,
                        "text": d.text,
                        "answer": d.answer,
                        "images": list(d.image_paths),
                        "rank": cand_rank_map[d.id][0] if d.id in cand_rank_map else None,
                        "score": cand_rank_map[d.id][1] if d.id in cand_rank_map else None,
                    }
                    for d in ep.demos
                ],
                "transforms": [t.to_dict() for t in ep.transforms],
            },
            "preview_format": rendered.format,
            "rendered": rendered.to_dict(),
            "prediction_state": pred_info,
            "candidates": candidate_rows,
        }

    def select_active(self, index: int) -> dict[str, Any]:
        if not (0 <= index < len(self.plan.episodes)):
            raise IndexError(f"Episode index {index} out of range.")
        self.active_index = index
        return self.get_state()

    def _replace_active_episode(self, new_ep: Episode) -> dict[str, Any]:
        eps = list(self.plan.episodes)
        eps[self.active_index] = new_ep
        self.plan = EpisodePlan(
            plan_id=self.plan.plan_id,
            bank_ref=self.plan.bank_ref,
            episodes=tuple(eps),
            version=self.plan.version + 1,
            parent_plan_id=self.plan.parent_plan_id or self.plan.plan_id,
            metadata={**self.plan.metadata, "edited_in_ui": True},
        )
        self._refresh_allowed_media()
        return self.get_state()

    def edit_active(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.snapshot_only:
            raise ValueError("Only selected examples are available. Open the full bank to edit.")
        ep = self.active_episode
        if action == "add":
            new_ep = self.pipeline.add_demo(ep, str(payload["demo_id"]), position=payload.get("position"))
            return self._replace_active_episode(new_ep)
        if action == "remove":
            if "index" in payload and payload["index"] is not None:
                new_ep = self.pipeline.remove_demo(ep, index=int(payload["index"]))
            else:
                new_ep = self.pipeline.remove_demo(ep, demo_id=str(payload["demo_id"]))
            return self._replace_active_episode(new_ep)
        if action == "replace":
            new_ep = self.pipeline.replace_demo(ep, int(payload["index"]), str(payload["demo_id"]))
            return self._replace_active_episode(new_ep)
        if action == "reorder":
            new_ep = self.pipeline.reorder_demos(ep, [str(x) for x in payload["demo_ids"]])
            return self._replace_active_episode(new_ep)
        if action == "set_demos":
            new_ep = self.pipeline.edit_episode(ep, demo_ids=[str(x) for x in payload["demo_ids"]])
            return self._replace_active_episode(new_ep)
        if action == "set_format":
            fmt = str(payload["format"])
            if fmt not in ("single_turn_interleaved", "multi_turn_chat"):
                raise ValueError(f"Unsupported format: {fmt!r}")
            d = ep.prompt_config.to_dict()
            d["format"] = fmt
            new_ep = self.pipeline.edit_episode(
                ep,
                prompt_config=PromptConfig.from_dict(d),
                transform_name="set_prompt_format",
                transform_details={"format": fmt},
            )
            return self._replace_active_episode(new_ep)
        raise ValueError(f"Unsupported edit action: {action!r}")

    def predict_active(self) -> dict[str, Any]:
        ep = self.active_episode
        rec = self.pipeline.predict(ep)
        self._register_prediction(rec)
        return self.get_state()

    def save_plan(self, target_path: str | Path | None = None) -> dict[str, Any]:
        if self.snapshot_only:
            raise ValueError("Cannot save a partial snapshot as a full bank.")
        dest = Path(target_path or self.default_save_path).expanduser().resolve()
        if dest.name == "plan.json" and dest.with_name("run_manifest.json").exists():
            raise ValueError("Save edits under a new name to preserve the evaluation run.")
        ensure_dir(dest.parent)
        bank_ref = self.plan.bank_ref
        if not bank_ref.path or not Path(bank_ref.path).exists():
            bank_dir = dest.parent / f"{dest.stem}_bank"
            self.bank.save(bank_dir)
            self.plan = EpisodePlan(
                plan_id=self.plan.plan_id,
                bank_ref=self.bank.ref,
                episodes=self.plan.episodes,
                version=self.plan.version,
                parent_plan_id=self.plan.parent_plan_id,
                metadata=dict(self.plan.metadata),
            )
        write_json(dest, self.plan.to_dict())
        write_json(plan_labels_path(dest), {k: v.to_dict() for k, v in self._labels.items()})
        valid_preds = [
            p.to_dict()
            for ep in self.plan.episodes
            if (p := self.get_valid_prediction(ep)) is not None
        ]
        write_jsonl(dest.parent / f"{dest.stem}_predictions.jsonl", valid_preds)

        return {
            "saved_path": str(dest),
            "plan_id": self.plan.plan_id,
            "version": self.plan.version,
            "episode_fingerprints": {ep.episode_id: ep.episode_fingerprint for ep in self.plan.episodes},
            "valid_predictions_saved": len(valid_preds),
        }

    @classmethod
    def for_demo(
        cls,
        *,
        text_only: bool = False,
        config_path: str | Path | None = None,
        plan_path: str | Path | None = None,
    ) -> UIController:
        if plan_path is not None:
            return cls.for_view(plan_path, mode="demo")

        if config_path is not None:
            session, cfg = Session.from_config(config_path)
            queries, labels = load_queries_from_config(cfg)
            eval_cfg = cfg.get("evaluation") or {}
            k = int(eval_cfg.get("k", cfg.get("k", 2)))
            seed = eval_cfg.get("seed", cfg.get("seed", 42))
            plan = session.plan(queries, k=k, seed=seed)
            return cls(
                mode="demo",
                bank=session.bank,
                plan=plan,
                pipeline=session.pipeline,
                labels=labels,
                source_path=config_path,
            )

        if text_only:
            bank_samples = JsonlDataSource(get_sample_path("text_bank.jsonl"), name="support").load()
            query_samples = JsonlDataSource(get_sample_path("text_queries.jsonl"), name="support").load()
            bank = DemoBank.from_records(bank_samples, name="bundled_text_bank")
            selector = TextSimilaritySelector()
            backend = MockBackend(strategy="copy_first_demo", model_name="mock-text-demo")
        else:
            from ..encoders.image import HistogramImageEncoder
            from ..retrieval.selectors import WeightedFusionSelector

            bank_samples = JsonlDataSource(get_sample_path("mm_bank.jsonl"), name="shapes").load()
            query_samples = JsonlDataSource(get_sample_path("mm_vqa_queries.jsonl"), name="shapes_vqa").load()
            bank = DemoBank.from_records(bank_samples, name="bundled_mm_bank")
            selector = WeightedFusionSelector(
                image_encoder=HistogramImageEncoder(),
                image_weight=0.7,
                text_weight=0.3,
            )
            backend = MockBackend(strategy="copy_first_demo", model_name="mock-mm-demo")

        queries, labels = split_queries_and_labels(query_samples)
        session = Session(bank=bank, selector=selector, backend=backend)
        plan = session.plan(queries, k=2, seed=42)
        return cls(
            mode="demo_text" if text_only else "demo_multimodal",
            bank=bank,
            plan=plan,
            pipeline=session.pipeline,
            labels=labels,
        )

    @classmethod
    def for_view(cls, target: str | Path, *, mode: str = "view") -> UIController:
        p = Path(target).resolve()
        plan_file = p / "plan.json" if p.is_dir() else p
        pred_file = plan_file.with_name(f"{plan_file.stem}_predictions.jsonl")
        if plan_file.name == "plan.json" and not pred_file.exists():
            pred_file = plan_file.with_name("predictions.jsonl")
        lbl_file = plan_labels_path(plan_file)

        if not plan_file.exists():
            raise FileNotFoundError(f"Could not find plan.json at {plan_file}")

        plan = EpisodePlan.from_dict(read_json(plan_file))

        # Without a saved bank, only the demos in the plan can be recovered.
        bank: DemoBank
        try:
            bank = DemoBank.from_ref(plan.bank_ref)
            if bank.version != plan.bank_ref.version or len(bank) != plan.bank_ref.size:
                raise FileNotFoundError("Bank has changed since the run.")
        except FileNotFoundError:
            seen: dict[str, DemoRecord] = {}
            for ep in plan.episodes:
                for d in ep.demos:
                    seen[d.id] = d
            bank = DemoBank(list(seen.values()), ref=plan.bank_ref)

        preds = load_predictions(pred_file) if pred_file.exists() else []
        labels: dict[str, ReferenceLabel] = {}
        if lbl_file.exists():
            raw_lbl = read_json(lbl_file)
            labels = {k: ReferenceLabel.from_dict(v) for k, v in raw_lbl.items()}

        pipeline = ICLPipeline(bank=bank, backend=MockBackend(strategy="copy_first_demo"))
        return cls(
            mode=mode,
            bank=bank,
            plan=plan,
            pipeline=pipeline,
            predictions=preds,
            labels=labels,
            source_path=plan_file,
            default_save_path=plan_file.parent / f"{plan_file.stem}_v{plan.version + 1}.json",
        )


def dispatch_ui_request(
    controller: UIController,
    *,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    html_bytes: bytes | None = None,
) -> tuple[int, str, bytes]:
    """Route inspector requests independently of the HTTP server."""
    parsed = urllib.parse.urlparse(path)
    method_u = method.upper()

    def _json_resp(payload: Any, status: int = int(HTTPStatus.OK)) -> tuple[int, str, bytes]:
        return status, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8")

    if method_u == "GET":
        if parsed.path in ("/", "/index.html"):
            content = html_bytes if html_bytes is not None else _load_static_html().encode("utf-8")
            return int(HTTPStatus.OK), "text/html; charset=utf-8", content
        if parsed.path == "/api/state":
            return _json_resp(controller.get_state())
        if parsed.path == "/api/media":
            qs = urllib.parse.parse_qs(parsed.query)
            raw_path = (qs.get("path") or [""])[0]
            media_path = controller.is_allowed_media(raw_path)
            if media_path is None:
                return _json_resp({"error": "Media file not found or not authorized."}, int(HTTPStatus.NOT_FOUND))
            mime = mimetypes.guess_type(str(media_path))[0] or "application/octet-stream"
            return int(HTTPStatus.OK), mime, media_path.read_bytes()
        return _json_resp({"error": f"Unknown route: {parsed.path}"}, int(HTTPStatus.NOT_FOUND))

    if method_u == "POST":
        payload = body or {}
        try:
            if parsed.path == "/api/episode/select":
                return _json_resp(controller.select_active(int(payload["index"])))
            if parsed.path == "/api/episode/edit":
                return _json_resp(controller.edit_active(str(payload["action"]), payload))
            if parsed.path == "/api/episode/predict":
                return _json_resp(controller.predict_active())
            if parsed.path == "/api/save":
                return _json_resp(controller.save_plan(payload.get("path")))
            return _json_resp({"error": f"Unknown route: {parsed.path}"}, int(HTTPStatus.NOT_FOUND))
        except Exception as exc:
            return _json_resp({"error": str(exc)}, int(HTTPStatus.BAD_REQUEST))

    return _json_resp({"error": f"Unsupported method: {method}"}, int(HTTPStatus.METHOD_NOT_ALLOWED))


def create_ui_server(
    controller: UIController,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    """Serve the local episode inspector and its API."""
    html_bytes = _load_static_html().encode("utf-8")
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            with lock:
                status, ctype, data = dispatch_ui_request(
                    controller, method="GET", path=self.path, html_bytes=html_bytes
                )
            self._send(status, ctype, data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            with lock:
                status, ctype, data = dispatch_ui_request(
                    controller, method="POST", path=self.path, body=body, html_bytes=html_bytes
                )
            self._send(status, ctype, data)

    return ThreadingHTTPServer((host, port), _Handler)


def serve_ui(
    controller: UIController,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    server = create_ui_server(controller, host=host, port=port)
    actual_host, actual_port = server.server_address
    url = f"http://{actual_host}:{actual_port}/"
    print(f"ICLToolKit Inspector ({controller.mode}) running at {url}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping ICLToolKit Inspector.")
    finally:
        server.server_close()
