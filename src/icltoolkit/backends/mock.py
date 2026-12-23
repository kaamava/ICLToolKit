from __future__ import annotations

import re
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from ..core.exceptions import BackendCapabilityError, BackendExecutionError
from ..core.registry import default_registry
from ..core.types import BackendCapabilities, Episode, PredictionRecord, RenderedRequest


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_answers_from_rendered(rendered: RenderedRequest, answer_prefix: str = "Answer: ") -> list[str]:
    if rendered.format == "multi_turn_chat":
        return [m.text.strip() for m in rendered.messages if m.role == "assistant" and m.text.strip()]
    answers: list[str] = []
    escaped = re.escape(answer_prefix)
    pattern = re.compile(rf"(?:^|\n){escaped}([^\n]+)")
    for msg in rendered.messages:
        if msg.role == "user":
            for part in msg.parts:
                if part.type == "text" and part.text:
                    for match in pattern.finditer(part.text):
                        val = match.group(1).strip()
                        if val:
                            answers.append(val)
    return answers


class MockBackend:
    """Deterministic offline inference with optional delays and simulated failures."""

    def __init__(
        self,
        *,
        strategy: str = "copy_first_demo",
        model_name: str = "mock-offline-v1",
        fixed_map: dict[str, str] | None = None,
        zero_shot_answer: str = "",
        supports_multi_turn: bool = True,
        supports_images: bool = True,
        per_query_delay_s: dict[str, float] | None = None,
        return_order: list[str] | None = None,
        fail_query_ids: set[str] | list[str] | None = None,
        timeout_query_ids: set[str] | list[str] | None = None,
    ) -> None:
        self.name = "mock"
        self.strategy = strategy
        self.model_name = model_name
        self.fixed_map = dict(fixed_map or {})
        self.zero_shot_answer = zero_shot_answer
        self.per_query_delay_s = dict(per_query_delay_s or {})
        self.return_order = list(return_order) if return_order is not None else None
        self.fail_query_ids = set(fail_query_ids or ())
        self.timeout_query_ids = set(timeout_query_ids or ())
        self.capabilities = BackendCapabilities(
            supports_single_turn=True,
            supports_multi_turn=supports_multi_turn,
            supports_images=supports_images,
            supports_text=True,
            supports_batch_async=True,
        )
        self.call_history: list[dict[str, Any]] = []

    def cache_identity(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "fixed_map": self.fixed_map,
            "zero_shot_answer": self.zero_shot_answer,
        }

    def generate(self, episode: Episode, rendered: RenderedRequest) -> PredictionRecord:
        if rendered.format == "multi_turn_chat" and not self.capabilities.supports_multi_turn:
            raise BackendCapabilityError(
                f"Backend {self.name!r} ({self.model_name}) does not support multi_turn_chat inference."
            )
        t0 = time.perf_counter()
        delay = self.per_query_delay_s.get(episode.query.id, 0.0)
        if delay > 0:
            time.sleep(delay)

        self.call_history.append(
            {
                "episode_id": episode.episode_id,
                "query_id": episode.query.id,
                "request_fingerprint": rendered.request_fingerprint,
                "episode_fingerprint": episode.episode_fingerprint,
                "image_order": list(rendered.image_order),
            }
        )

        if episode.query.id in self.timeout_query_ids:
            raise BackendExecutionError(
                f"Simulated read timeout for query {episode.query.id!r}",
                retryable=False,
                state_unknown=True,
            )
        if episode.query.id in self.fail_query_ids:
            raise BackendExecutionError(
                f"Simulated backend error for query {episode.query.id!r}",
                retryable=True,
                state_unknown=False,
            )

        prefix = episode.prompt_config.answer_prefix
        rendered_answers = _extract_answers_from_rendered(rendered, answer_prefix=prefix)

        if self.strategy == "copy_first_demo":
            pred = rendered_answers[0] if rendered_answers else self.zero_shot_answer
        elif self.strategy == "copy_last_demo":
            pred = rendered_answers[-1] if rendered_answers else self.zero_shot_answer
        elif self.strategy == "majority_demo":
            if rendered_answers:
                counts = Counter(rendered_answers)
                pred = max(counts.items(), key=lambda kv: (kv[1], -rendered_answers.index(kv[0])))[0]
            else:
                pred = self.zero_shot_answer
        elif self.strategy == "fixed_map":
            pred = self.fixed_map.get(episode.query.id, self.zero_shot_answer)
        elif self.strategy == "echo_query":
            pred = episode.query.text
        else:
            raise ValueError(f"Unsupported MockBackend strategy: {self.strategy!r}")

        elapsed = (time.perf_counter() - t0) * 1000.0
        return PredictionRecord(
            episode_id=episode.episode_id,
            query_id=episode.query.id,
            episode_fingerprint=episode.episode_fingerprint,
            request_fingerprint=rendered.request_fingerprint,
            backend_name=self.name,
            model_name=self.model_name,
            prediction=pred,
            status="ok",
            latency_ms=round(elapsed, 3),
            usage={"prompt_chars": sum(len(m.text) for m in rendered.messages), "completion_chars": len(pred)},
            trace=rendered.trace.to_dict() if rendered.trace is not None else None,
            timestamp=_now_iso(),
        )

    def generate_batch(
        self,
        items: list[tuple[Episode, RenderedRequest]],
    ) -> list[PredictionRecord]:
        """Return records in the configured order to simulate asynchronous completion."""
        ordered_items = list(items)
        if self.return_order is not None:
            order_rank = {qid: idx for idx, qid in enumerate(self.return_order)}
            ordered_items.sort(
                key=lambda pair: (order_rank.get(pair[0].query.id, len(order_rank)), pair[0].episode_id)
            )
        results: list[PredictionRecord] = []
        for ep, rendered in ordered_items:
            try:
                results.append(self.generate(ep, rendered))
            except BackendExecutionError as exc:
                status = "uncertain_timeout" if exc.state_unknown else "failed"
                results.append(
                    PredictionRecord(
                        episode_id=ep.episode_id,
                        query_id=ep.query.id,
                        episode_fingerprint=ep.episode_fingerprint,
                        request_fingerprint=rendered.request_fingerprint,
                        backend_name=self.name,
                        model_name=self.model_name,
                        prediction="",
                        status=status,  # type: ignore[arg-type]
                        error=str(exc),
                        trace=rendered.trace.to_dict() if rendered.trace is not None else None,
                        timestamp=_now_iso(),
                    )
                )
        return results


default_registry.register("backend", "mock", MockBackend)
default_registry.register("backend", "mock_first_demo", lambda **kw: MockBackend(strategy="copy_first_demo", **kw))
