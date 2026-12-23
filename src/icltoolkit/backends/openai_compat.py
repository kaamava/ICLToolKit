from __future__ import annotations

import base64
import http.client
import json
import mimetypes
import os
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from urllib.parse import parse_qsl, urlsplit
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..core.exceptions import BackendCapabilityError, BackendExecutionError
from ..core.inference import backend_fingerprint, inference_fingerprint
from ..core.registry import default_registry
from ..core.types import (
    BackendCapabilities,
    ContentPart,
    Episode,
    PredictionRecord,
    RenderedRequest,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _encode_image_part(part: ContentPart) -> dict[str, Any]:
    assert part.image_path is not None
    raw = part.image_path
    if raw.startswith(("http://", "https://", "data:")):
        url = raw
    else:
        p = Path(raw)
        if not p.is_file():
            raise FileNotFoundError(f"Image file not found for OpenAI-compatible request: {p}")
        mime = part.mime_type or mimetypes.guess_type(str(p))[0] or "image/png"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        url = f"data:{mime};base64,{b64}"
    return {"type": "image_url", "image_url": {"url": url}}


def rendered_to_openai_messages(rendered: RenderedRequest) -> list[dict[str, Any]]:
    """Convert local images to data URLs and preserve remote URLs."""
    out: list[dict[str, Any]] = []
    for msg in rendered.messages:
        has_images = any(p.type == "image" for p in msg.parts)
        if not has_images:
            out.append({"role": msg.role, "content": msg.text})
        else:
            content_list: list[dict[str, Any]] = []
            for p in msg.parts:
                if p.type == "text":
                    content_list.append({"type": "text", "text": p.text or ""})
                elif p.type == "image":
                    content_list.append(_encode_image_part(p))
            out.append({"role": msg.role, "content": content_list})
    return out


class OpenAICompatBackend:
    """Send Chat Completions requests with bounded retries and optional idempotency."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 60.0,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        temperature: float = 0.0,
        max_tokens: int | None = 512,
        concurrency: int = 4,
        idempotent: bool = False,
        idempotency_header: str = "Idempotency-Key",
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        supports_multi_turn: bool = True,
        supports_images: bool = True,
        allow_empty_api_key: bool = False,
        http_transport: Any = None,
    ) -> None:
        self.name = "openai_compat"
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base = float(backoff_base)
        self.temperature = float(temperature)
        self.max_tokens = max_tokens
        self.concurrency = max(1, int(concurrency))
        self.idempotent = bool(idempotent)
        self.idempotency_header = idempotency_header
        self.extra_headers = dict(extra_headers or {})
        self.extra_body = dict(extra_body or {})
        if {"model", "messages"} & self.extra_body.keys():
            raise ValueError("extra_body cannot replace the configured model or rendered messages.")
        self.allow_empty_api_key = bool(allow_empty_api_key)
        self.http_transport = http_transport
        self.capabilities = BackendCapabilities(
            supports_single_turn=True,
            supports_multi_turn=supports_multi_turn,
            supports_images=supports_images,
            supports_text=True,
            supports_batch_async=True,
        )

    def _endpoint(self) -> str:
        url = urlsplit(self.base_url)
        path = url.path.rstrip("/")
        if not path.endswith("/chat/completions"):
            path += "/chat/completions"
        return url._replace(path=path, fragment="").geturl()

    def cache_identity(self) -> dict[str, Any]:
        endpoint = urlsplit(self._endpoint())
        return {
            "model": self.model_name,
            "endpoint": (endpoint.scheme, endpoint.hostname, endpoint.port, endpoint.path),
            "routing": [
                (k, v)
                for k, v in parse_qsl(endpoint.query)
                if k.lower() in ("api-version", "deployment", "model", "version")
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "extra_body": self.extra_body,
            "routing_headers": {
                k.lower(): v
                for k, v in self.extra_headers.items()
                if k.lower() in ("x-model", "x-deployment", "openai-version", "api-version")
            },
        }

    def _resolve_api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "")
        if not key and not self.allow_empty_api_key:
            raise BackendExecutionError(
                f"Environment variable {self.api_key_env!r} is not set for OpenAICompatBackend.",
                retryable=False,
                state_unknown=False,
            )
        return key

    def build_payload(self, rendered: RenderedRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": rendered_to_openai_messages(rendered),
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        payload.update(self.extra_body)
        return payload

    def _post_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> tuple[int, dict[str, str], str]:
        if self.http_transport is not None:
            try:
                return self.http_transport(url, headers, payload, self.timeout)
            except (TimeoutError, socket.timeout, ConnectionResetError, http.client.IncompleteRead):
                raise BackendExecutionError(
                    f"Request timed out after {self.timeout}s with unknown remote execution state",
                    retryable=self.idempotent,
                    state_unknown=True,
                ) from None
            except ConnectionRefusedError:
                raise BackendExecutionError(
                    "Connection refused before remote execution",
                    retryable=True,
                    state_unknown=False,
                ) from None
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status = int(resp.status)
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                text = resp.read().decode("utf-8")
                return status, resp_headers, text
        except urllib.error.HTTPError as exc:
            resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            return int(exc.code), resp_headers, err_body
        except (TimeoutError, socket.timeout, ConnectionResetError, http.client.IncompleteRead):
            raise BackendExecutionError(
                f"Request timed out after {self.timeout}s with unknown remote execution state",
                retryable=self.idempotent,
                state_unknown=True,
            ) from None
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, (TimeoutError, socket.timeout)):
                raise BackendExecutionError(
                    f"Request timed out after {self.timeout}s with unknown remote execution state",
                    retryable=self.idempotent,
                    state_unknown=True,
                ) from None
            if isinstance(reason, ConnectionRefusedError):
                raise BackendExecutionError(
                    "Connection refused before remote execution",
                    retryable=True,
                    state_unknown=False,
                ) from None
            raise BackendExecutionError(
                "Transport error with potentially unknown remote execution state",
                retryable=self.idempotent,
                state_unknown=True,
            ) from None

    def generate(
        self,
        episode: Episode,
        rendered: RenderedRequest,
        *,
        before_send: Callable[[Episode], None] | None = None,
    ) -> PredictionRecord:
        if rendered.image_order and not self.capabilities.supports_images:
            raise BackendCapabilityError(f"Backend {self.name!r} does not support images.")
        if rendered.format == "multi_turn_chat" and not self.capabilities.supports_multi_turn:
            raise BackendCapabilityError(
                f"Backend {self.name!r} does not support multi_turn_chat inference."
            )
        api_key = self._resolve_api_key()
        url = self._endpoint()
        payload = self.build_payload(rendered)
        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request_id = inference_fingerprint(backend_fingerprint(self), episode, rendered)
        if self.idempotent:
            headers[self.idempotency_header] = f"icl-{request_id}"
        if before_send is not None:
            before_send(episode)

        t0 = time.perf_counter()
        attempt = 0
        while True:
            attempt += 1
            try:
                status, resp_headers, text = self._post_json(url, headers, payload)
            except BackendExecutionError as exc:
                if exc.state_unknown and not self.idempotent:
                    # A timeout can follow a billable request.
                    raise
                if exc.retryable and attempt <= self.max_retries:
                    time.sleep(self.backoff_base * (2 ** (attempt - 1)))
                    continue
                raise

            if 200 <= status < 300:
                try:
                    parsed = json.loads(text)
                    choice = parsed["choices"][0]
                    content = choice["message"]["content"]
                    if isinstance(content, list):
                        pred = "".join(
                            c.get("text", "")
                            for c in content
                            if isinstance(c, dict) and c.get("type") == "text"
                        )
                    else:
                        pred = str(content or "")
                except (ValueError, IndexError, KeyError, TypeError):
                    raise BackendExecutionError(
                        "Malformed OpenAI-compatible JSON response",
                        retryable=False,
                        state_unknown=False,
                        status_code=status,
                    ) from None

                elapsed = (time.perf_counter() - t0) * 1000.0
                return PredictionRecord(
                    episode_id=episode.episode_id,
                    query_id=episode.query.id,
                    episode_fingerprint=episode.episode_fingerprint,
                    request_fingerprint=rendered.request_fingerprint,
                    backend_name=self.name,
                    model_name=self.model_name,
                    prediction=pred.strip(),
                    inference_fingerprint=request_id,
                    status="ok" if pred.strip() else "failed",
                    error=None if pred.strip() else "Empty API response",
                    latency_ms=round(elapsed, 3),
                    usage=dict(parsed.get("usage") or {}),
                    raw_response={"id": parsed.get("id"), "model": parsed.get("model")},
                    trace=rendered.trace.to_dict() if rendered.trace is not None else None,
                    timestamp=_now_iso(),
                )

            if status == 429:
                if attempt <= self.max_retries:
                    retry_after = resp_headers.get("retry-after")
                    try:
                        sleep_s = (
                            float(retry_after)
                            if retry_after is not None
                            else self.backoff_base * (2 ** (attempt - 1))
                        )
                    except ValueError:
                        sleep_s = self.backoff_base * (2 ** (attempt - 1))
                    time.sleep(max(0.0, sleep_s))
                    continue
                raise BackendExecutionError(
                    f"Rate limited (HTTP 429) after {attempt} attempts",
                    retryable=True,
                    state_unknown=False,
                    status_code=429,
                )

            # A gateway failure can occur after dispatch.
            if status in (408, 502, 504):
                if self.idempotent and attempt <= self.max_retries:
                    time.sleep(self.backoff_base * (2 ** (attempt - 1)))
                    continue
                raise BackendExecutionError(
                    f"HTTP {status} with unknown remote execution state",
                    retryable=self.idempotent,
                    state_unknown=True,
                    status_code=status,
                )
            if status == 503:
                if attempt <= self.max_retries:
                    time.sleep(self.backoff_base * (2 ** (attempt - 1)))
                    continue
                raise BackendExecutionError(
                    f"Transient HTTP {status} after {attempt} attempts",
                    retryable=True,
                    state_unknown=False,
                    status_code=status,
                )

            raise BackendExecutionError(
                f"HTTP {status} from OpenAI-compatible backend",
                retryable=False,
                state_unknown=False,
                status_code=status,
            )

    def generate_batch(
        self,
        items: list[tuple[Episode, RenderedRequest]],
        *,
        concurrency: int | None = None,
        before_send: Callable[[Episode], None] | None = None,
        on_result: Callable[[PredictionRecord], None] | None = None,
    ) -> list[PredictionRecord]:
        """Report completed requests through on_result before returning the batch."""
        workers = max(1, int(concurrency or self.concurrency))

        def _safe_one(pair: tuple[Episode, RenderedRequest]) -> PredictionRecord:
            ep, rendered = pair
            try:
                record = self.generate(ep, rendered, before_send=before_send)
            except BackendExecutionError as exc:
                status = "uncertain_timeout" if exc.state_unknown else "failed"
                record = PredictionRecord(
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

            if on_result is not None:
                on_result(record)
            return record

        if workers == 1 or len(items) <= 1:
            return [_safe_one(pair) for pair in items]

        records: list[PredictionRecord] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_safe_one, pair) for pair in items]
            for fut in as_completed(futures):
                records.append(fut.result())
        return records


default_registry.register("backend", "openai_compat", OpenAICompatBackend)
default_registry.register("backend", "openai", OpenAICompatBackend)
