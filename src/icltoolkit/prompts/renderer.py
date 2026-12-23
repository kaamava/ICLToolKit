from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

from ..core.exceptions import PromptBudgetError
from ..core.fingerprint import fingerprint
from ..core.types import (
    ContentPart,
    DemoRecord,
    PromptConfig,
    Query,
    RenderedMessage,
    RenderedRequest,
    RenderTrace,
    TransformRecord,
)

TraceMode = Literal["off", "summary", "sample", "full"]


def estimate_tokens(char_count: int, num_images: int, *, image_token_cost: int = 256) -> int:
    """Estimate prompt cost for budget checks."""
    text_tokens = int(math.ceil(char_count / 4.0)) if char_count > 0 else 0
    return text_tokens + num_images * image_token_cost


def compute_request_fingerprint(
    messages: Sequence[RenderedMessage],
    *,
    prompt_format: str,
) -> str:
    """Fingerprint the rendered messages in media order."""
    payload = {
        "format": prompt_format,
        "messages": [
            {
                "role": msg.role,
                "parts": [
                    {"type": "text", "text": p.text}
                    if p.type == "text"
                    else {
                        "type": "image",
                        "media": p.media_content_identity(),
                        **({"id": p.image_id} if p.image_id else {}),
                        **({"mime": p.mime_type} if p.mime_type else {}),
                    }
                    for p in msg.parts
                ],
            }
            for msg in messages
        ],
    }
    return fingerprint(payload, prefix="req_", length=20)


def compute_episode_fingerprint(
    *,
    query_id: str,
    bank_version: str,
    demos: Sequence[DemoRecord],
    seed: int | None,
    actual_k: int,
    transforms: Sequence[TransformRecord],
    request_fingerprint: str,
) -> str:
    """Bind the request to the bank, demos, seed, and transformations."""
    payload = {
        "query_id": query_id,
        "bank_version": bank_version,
        "demos": [(d.id, d.content_fingerprint()) for d in demos],
        "seed": seed,
        "actual_k": actual_k,
        "transforms": [t.to_dict() for t in transforms],
        "request_fingerprint": request_fingerprint,
    }
    return fingerprint(payload, prefix="ep_", length=20)


def _merge_adjacent_text_parts(parts: list[ContentPart]) -> tuple[ContentPart, ...]:
    merged: list[ContentPart] = []
    for part in parts:
        if part.type == "text" and merged and merged[-1].type == "text":
            prev_text = merged[-1].text or ""
            cur_text = part.text or ""
            merged[-1] = ContentPart.from_text(prev_text + cur_text)
        else:
            merged.append(part)
    return tuple(merged)


class PromptRenderer:
    """Render an episode and enforce its input budgets."""

    def render(
        self,
        query: Query,
        demos: Sequence[DemoRecord],
        config: PromptConfig | None = None,
        *,
        trace_mode: TraceMode = "off",
        sample_index: int = 0,
        trace_sample_rate: int = 10,
    ) -> RenderedRequest:
        cfg = config or PromptConfig()
        ordered_demos = list(demos)
        has_demos = len(ordered_demos) > 0
        include_provenance = trace_mode == "full" or (
            trace_mode == "sample" and (sample_index % max(1, trace_sample_rate) == 0)
        )
        build_trace = trace_mode != "off" and (
            trace_mode in ("summary", "full")
            or (trace_mode == "sample" and (sample_index % max(1, trace_sample_rate) == 0))
        )
        provenance: list[dict[str, Any]] = []

        # Zero-shot prompts preserve the original query, including its formatting.
        if not has_demos:
            msg = RenderedMessage(role="user", parts=tuple(query.parts))
            messages: tuple[RenderedMessage, ...] = (msg,)
            instruction_added = False
            if include_provenance:
                for p in query.parts:
                    provenance.append(
                        {
                            "source": "query",
                            "query_id": query.id,
                            "role": "user",
                            "type": p.type,
                        }
                    )
        elif cfg.format == "single_turn_interleaved":
            parts: list[ContentPart] = []
            instruction_added = False
            if cfg.add_instruction and cfg.instruction:
                parts.append(ContentPart.from_text(cfg.instruction + cfg.separator))
                instruction_added = True
                if include_provenance:
                    provenance.append({"source": "instruction", "role": "user", "type": "text"})

            for demo_idx, demo in enumerate(ordered_demos):
                if cfg.demo_prefix:
                    prefix_text = cfg.demo_prefix.format(index=demo_idx + 1, id=demo.id)
                    parts.append(ContentPart.from_text(prefix_text))
                for p in demo.parts:
                    parts.append(p)
                    if include_provenance:
                        provenance.append(
                            {
                                "source": "demo_input",
                                "demo_id": demo.id,
                                "demo_index": demo_idx,
                                "role": "user",
                                "type": p.type,
                            }
                        )
                ans_text = f"\n{cfg.answer_prefix}{demo.answer}"
                parts.append(ContentPart.from_text(ans_text + cfg.separator))
                if include_provenance:
                    provenance.append(
                        {
                            "source": "demo_answer",
                            "demo_id": demo.id,
                            "demo_index": demo_idx,
                            "role": "user",
                            "type": "text",
                        }
                    )

            if cfg.query_prefix:
                parts.append(ContentPart.from_text(cfg.query_prefix))
            for p in query.parts:
                parts.append(p)
                if include_provenance:
                    provenance.append(
                        {
                            "source": "query",
                            "query_id": query.id,
                            "role": "user",
                            "type": p.type,
                        }
                    )

            messages = (RenderedMessage(role="user", parts=_merge_adjacent_text_parts(parts)),)
        elif cfg.format == "multi_turn_chat":
            msg_list: list[RenderedMessage] = []
            instruction_added = False
            for demo_idx, demo in enumerate(ordered_demos):
                user_parts: list[ContentPart] = []
                if demo_idx == 0 and cfg.add_instruction and cfg.instruction:
                    user_parts.append(ContentPart.from_text(cfg.instruction + cfg.separator))
                    instruction_added = True
                    if include_provenance:
                        provenance.append({"source": "instruction", "role": "user", "type": "text"})
                if cfg.demo_prefix:
                    user_parts.append(
                        ContentPart.from_text(cfg.demo_prefix.format(index=demo_idx + 1, id=demo.id))
                    )
                for p in demo.parts:
                    user_parts.append(p)
                    if include_provenance:
                        provenance.append(
                            {
                                "source": "demo_input",
                                "demo_id": demo.id,
                                "demo_index": demo_idx,
                                "role": "user",
                                "type": p.type,
                            }
                        )
                msg_list.append(
                    RenderedMessage(role="user", parts=_merge_adjacent_text_parts(user_parts))
                )
                msg_list.append(
                    RenderedMessage(
                        role="assistant",
                        parts=(ContentPart.from_text(demo.answer),),
                    )
                )
                if include_provenance:
                    provenance.append(
                        {
                            "source": "demo_answer",
                            "demo_id": demo.id,
                            "demo_index": demo_idx,
                            "role": "assistant",
                            "type": "text",
                        }
                    )

            q_parts: list[ContentPart] = []
            if cfg.query_prefix:
                q_parts.append(ContentPart.from_text(cfg.query_prefix))
            for p in query.parts:
                q_parts.append(p)
                if include_provenance:
                    provenance.append(
                        {
                            "source": "query",
                            "query_id": query.id,
                            "role": "user",
                            "type": p.type,
                        }
                    )
            msg_list.append(
                RenderedMessage(role="user", parts=_merge_adjacent_text_parts(q_parts))
            )
            messages = tuple(msg_list)
        else:
            raise ValueError(f"Unsupported prompt format: {cfg.format!r}")

        image_order: list[str] = []
        char_count = 0
        for msg in messages:
            for p in msg.parts:
                if p.type == "image" and p.image_path:
                    image_order.append(p.image_path)
                elif p.type == "text" and p.text:
                    char_count += len(p.text)

        num_images = len(image_order)
        est_tokens = estimate_tokens(char_count, num_images)

        if cfg.max_images is not None and num_images > cfg.max_images:
            raise PromptBudgetError(
                f"Prompt image count ({num_images}) exceeds max_images budget ({cfg.max_images}) "
                f"for query {query.id!r}. Silent dropping is disallowed."
            )
        if cfg.max_chars is not None and char_count > cfg.max_chars:
            raise PromptBudgetError(
                f"Prompt character length ({char_count}) exceeds max_chars budget ({cfg.max_chars}) "
                f"for query {query.id!r}. Silent truncation is disallowed."
            )
        if cfg.max_estimated_tokens is not None and est_tokens > cfg.max_estimated_tokens:
            raise PromptBudgetError(
                f"Prompt estimated tokens ({est_tokens}) exceeds max_estimated_tokens budget "
                f"({cfg.max_estimated_tokens}) for query {query.id!r}. Silent truncation is disallowed."
            )

        req_fp = compute_request_fingerprint(messages, prompt_format=cfg.format)
        trace: RenderTrace | None = None
        if build_trace:
            trace = RenderTrace(
                mode=trace_mode,  # type: ignore[arg-type]
                format=cfg.format,
                instruction_added=instruction_added,
                num_demos=len(ordered_demos),
                num_images=num_images,
                image_order=tuple(image_order),
                char_count=char_count,
                estimated_tokens=est_tokens,
                part_provenance=tuple(provenance) if include_provenance else (),
            )

        return RenderedRequest(
            messages=messages,
            format=cfg.format,
            request_fingerprint=req_fp,
            image_order=tuple(image_order),
            trace=trace,
        )
