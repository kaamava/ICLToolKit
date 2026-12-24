"""Immutable records for selection, inference, and scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

from .fingerprint import file_sha256, fingerprint

DEFAULT_PROMPT_INSTRUCTION = (
    "Learn form the provided demonstrations and use what you have learned to answer the query."
)

RESERVED_LABEL_KEYS = frozenset({"answer", "answers", "reference_answer", "ground_truth", "label"})


@dataclass(frozen=True)
class ContentPart:
    """One text or image segment."""

    type: Literal["text", "image"]
    text: str | None = None
    image_path: str | None = None
    image_id: str | None = None
    mime_type: str | None = None

    def __post_init__(self) -> None:
        if self.type == "text":
            if self.text is None:
                raise ValueError("Text ContentPart requires `text` to be set.")
        elif self.type == "image":
            if not self.image_path:
                raise ValueError("Image ContentPart requires `image_path` to be set.")
        else:
            raise ValueError(f"Unsupported ContentPart type: {self.type!r}")

    @classmethod
    def from_text(cls, text: str) -> ContentPart:
        return cls(type="text", text=str(text))

    @classmethod
    def from_image(
        cls,
        image_path: str | Path,
        *,
        image_id: str | None = None,
        mime_type: str | None = None,
    ) -> ContentPart:
        return cls(
            type="image",
            image_path=str(image_path),
            image_id=image_id,
            mime_type=mime_type,
        )

    def media_identity(self) -> str:
        """Prefer the image ID, then local content or a remote reference."""
        if self.type != "image":
            return ""
        if self.image_id:
            return f"id:{self.image_id}"
        return self.media_content_identity()

    def media_content_identity(self) -> str:
        """Identify image content independently of user-supplied IDs."""
        assert self.image_path is not None
        if self.image_path.startswith(("http://", "https://", "data:")):
            return fingerprint(self.image_path, prefix="uri:", length=32)
        p = Path(self.image_path)
        if p.is_file():
            return f"sha256:{file_sha256(p)[:24]}"
        return f"path:{self.image_path}"

    def to_dict(self) -> dict[str, Any]:
        if self.type == "text":
            return {"type": "text", "text": self.text}
        out: dict[str, Any] = {"type": "image", "image_path": self.image_path}
        if self.image_id is not None:
            out["image_id"] = self.image_id
        if self.mime_type is not None:
            out["mime_type"] = self.mime_type
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContentPart:
        part_type = data["type"]
        if part_type == "text":
            return cls.from_text(data["text"])
        if part_type == "image":
            return cls.from_image(
                data["image_path"],
                image_id=data.get("image_id"),
                mime_type=data.get("mime_type"),
            )
        raise ValueError(f"Unknown ContentPart type: {part_type!r}")


def _record_metadata(data: dict[str, Any]) -> dict[str, Any]:
    meta = dict(data.get("metadata") or {})
    for key in ("doc_id", "document_id", "image_group", "image_id"):
        if key in data:
            meta.setdefault(key, data[key])
    return meta


def _sanitize_query_metadata(meta: dict[str, Any] | None) -> dict[str, Any]:
    if not meta:
        return {}
    return {k: v for k, v in meta.items() if k.lower() not in RESERVED_LABEL_KEYS}


def _derive_group_id(
    item_id: str,
    group_id: str | None,
    parts: tuple[ContentPart, ...],
    metadata: dict[str, Any],
) -> str:
    if group_id:
        return str(group_id)
    for key in ("group_id", "doc_id", "document_id", "image_group"):
        val = metadata.get(key)
        if val is not None and str(val).strip():
            return str(val)
    image_ids = [p.media_identity() for p in parts if p.type == "image"]
    if image_ids:
        return fingerprint({"images": image_ids}, prefix="imggrp_", length=16)
    return str(item_id)


@dataclass(frozen=True)
class Sample:
    """Source record for demonstrations, evaluation, or training."""

    id: str
    parts: tuple[ContentPart, ...]
    answer: str | None = None
    acceptable_answers: tuple[str, ...] = ()
    source: str = "default"
    split: str = "train"
    subset: str | None = None
    group_id: str | None = None
    task_type: str = "generic"
    choices: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.parts if p.type == "text" and p.text is not None)

    @property
    def image_paths(self) -> tuple[str, ...]:
        return tuple(p.image_path for p in self.parts if p.type == "image" and p.image_path)

    @property
    def has_images(self) -> bool:
        return any(p.type == "image" for p in self.parts)

    @property
    def effective_group_id(self) -> str:
        return _derive_group_id(self.id, self.group_id, self.parts, self.metadata)

    def to_demo(self) -> DemoRecord:
        if self.answer is None:
            raise ValueError(f"Sample {self.id!r} has no answer and cannot become a DemoRecord.")
        return DemoRecord(
            id=self.id,
            parts=self.parts,
            answer=str(self.answer),
            source=self.source,
            split=self.split,
            subset=self.subset,
            group_id=self.effective_group_id,
            task_type=self.task_type,
            choices=dict(self.choices),
            metadata=dict(self.metadata),
        )

    def to_query(self) -> Query:
        """Remove reference answers before selection and inference."""
        return Query(
            id=self.id,
            parts=self.parts,
            source=self.source,
            split=self.split,
            subset=self.subset,
            group_id=self.effective_group_id,
            task_type=self.task_type,
            choices=dict(self.choices),
            metadata=_sanitize_query_metadata(self.metadata),
        )

    def to_reference_label(self) -> ReferenceLabel | None:
        if self.answer is None:
            return None
        return ReferenceLabel(
            query_id=self.id,
            answer=str(self.answer),
            acceptable_answers=tuple(str(x) for x in self.acceptable_answers),
            metadata={"task_type": self.task_type, "choices": dict(self.choices)},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parts": [p.to_dict() for p in self.parts],
            "answer": self.answer,
            "acceptable_answers": list(self.acceptable_answers),
            "source": self.source,
            "split": self.split,
            "subset": self.subset,
            "group_id": self.group_id,
            "task_type": self.task_type,
            "choices": dict(self.choices),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Sample:
        parts = _parse_parts_from_record(data)
        if data.get("parts") is not None and data.get("choices"):
            parts = append_missing_choices(parts, data["choices"])
        acceptable = data.get("acceptable_answers") or data.get("answers") or ()
        if isinstance(acceptable, str):
            acceptable = (acceptable,)
        else:
            acceptable = tuple(str(x) for x in acceptable)
        answer = data.get("answer")
        if answer is None and acceptable:
            answer = acceptable[0]
        return cls(
            id=str(data["id"]),
            parts=parts,
            answer=None if answer is None else str(answer),
            acceptable_answers=acceptable,
            source=str(data.get("source", "default")),
            split=str(data.get("split", "train")),
            subset=data.get("subset"),
            group_id=data.get("group_id"),
            task_type=str(data.get("task_type", "generic")),
            choices=dict(data.get("choices") or {}),
            metadata=_record_metadata(data),
        )


def with_choices(text: str, choices: dict[str, str]) -> str:
    """Append missing options while preserving preformatted question templates."""
    missing = []
    for key, value in choices.items():
        letter = re.escape(str(key))
        label = rf"(?<!\w)(?:\({letter}\)|\[{letter}\]|{letter}[.):：、])"
        if not re.search(rf"{label}\s*{re.escape(str(value))}", text):
            missing.append(f"{key}. {value}")
    return "\n".join([text, *missing])


def append_missing_choices(
    parts: tuple[ContentPart, ...], choices: dict[str, str]
) -> tuple[ContentPart, ...]:
    text = "\n".join(p.text or "" for p in parts if p.type == "text")
    suffix = with_choices(text, choices)[len(text):]
    return (*parts, ContentPart.from_text(suffix)) if suffix else parts


def _parse_parts_from_record(data: dict[str, Any]) -> tuple[ContentPart, ...]:
    if "parts" in data and data["parts"] is not None:
        return tuple(
            p if isinstance(p, ContentPart) else ContentPart.from_dict(p)
            for p in data["parts"]
        )
    parts: list[ContentPart] = []
    images = data.get("images")
    image = data.get("image") or data.get("image_path")
    if images:
        for img in images:
            parts.append(ContentPart.from_image(img))
    elif image:
        if isinstance(image, (list, tuple)):
            for img in image:
                parts.append(ContentPart.from_image(img))
        else:
            parts.append(ContentPart.from_image(image))
    text_val = data.get("question")
    if text_val is None:
        text_val = data.get("text")
    if text_val is None:
        text_val = data.get("prompt")
    choices = data.get("choices") or {}
    if text_val is not None or choices:
        parts.append(ContentPart.from_text(with_choices(str(text_val) if text_val is not None else "", choices)))
    elif not parts:
        parts.append(ContentPart.from_text(""))
    return tuple(parts)


@dataclass(frozen=True)
class DemoRecord:
    """A labeled example in a demonstration bank."""

    id: str
    parts: tuple[ContentPart, ...]
    answer: str
    source: str = "default"
    split: str = "train"
    subset: str | None = None
    group_id: str | None = None
    task_type: str = "generic"
    choices: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.parts if p.type == "text" and p.text is not None)

    @property
    def image_paths(self) -> tuple[str, ...]:
        return tuple(p.image_path for p in self.parts if p.type == "image" and p.image_path)

    @property
    def has_images(self) -> bool:
        return any(p.type == "image" for p in self.parts)

    @property
    def effective_group_id(self) -> str:
        return _derive_group_id(self.id, self.group_id, self.parts, self.metadata)

    def content_fingerprint(self) -> str:
        return fingerprint(
            {
                "parts": [
                    {"type": "text", "text": p.text}
                    if p.type == "text"
                    else {"type": "image", "media": p.media_identity()}
                    for p in self.parts
                ],
                "answer": self.answer,
            },
            length=16,
        )

    def input_fingerprint(self) -> str:
        return fingerprint(
            {
                "parts": [
                    {"type": "text", "text": p.text}
                    if p.type == "text"
                    else {"type": "image", "media": p.media_identity()}
                    for p in self.parts
                ],
            },
            length=16,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parts": [p.to_dict() for p in self.parts],
            "answer": self.answer,
            "source": self.source,
            "split": self.split,
            "subset": self.subset,
            "group_id": self.effective_group_id,
            "task_type": self.task_type,
            "choices": dict(self.choices),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DemoRecord:
        parts = _parse_parts_from_record(data)
        return cls(
            id=str(data["id"]),
            parts=parts,
            answer=str(data["answer"]),
            source=str(data.get("source", "default")),
            split=str(data.get("split", "train")),
            subset=data.get("subset"),
            group_id=data.get("group_id"),
            task_type=str(data.get("task_type", "generic")),
            choices=dict(data.get("choices") or {}),
            metadata=_record_metadata(data),
        )


@dataclass(frozen=True)
class Query:
    """Model input with reference labels removed."""

    id: str
    parts: tuple[ContentPart, ...]
    source: str = "default"
    split: str = "eval"
    subset: str | None = None
    group_id: str | None = None
    task_type: str = "generic"
    choices: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        cleaned = _sanitize_query_metadata(self.metadata)
        object.__setattr__(self, "metadata", cleaned)

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.parts if p.type == "text" and p.text is not None)

    @property
    def image_paths(self) -> tuple[str, ...]:
        return tuple(p.image_path for p in self.parts if p.type == "image" and p.image_path)

    @property
    def has_images(self) -> bool:
        return any(p.type == "image" for p in self.parts)

    @property
    def effective_group_id(self) -> str:
        return _derive_group_id(self.id, self.group_id, self.parts, self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parts": [p.to_dict() for p in self.parts],
            "source": self.source,
            "split": self.split,
            "subset": self.subset,
            "group_id": self.effective_group_id,
            "task_type": self.task_type,
            "choices": dict(self.choices),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Query:
        parts = _parse_parts_from_record(data)
        return cls(
            id=str(data["id"]),
            parts=parts,
            source=str(data.get("source", "default")),
            split=str(data.get("split", "eval")),
            subset=data.get("subset"),
            group_id=data.get("group_id"),
            task_type=str(data.get("task_type", "generic")),
            choices=dict(data.get("choices") or {}),
            metadata=_sanitize_query_metadata(_record_metadata(data)),
        )


@dataclass(frozen=True)
class ReferenceLabel:
    """Ground truth kept separate from model inputs."""

    query_id: str
    answer: str
    acceptable_answers: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "answer": self.answer,
            "acceptable_answers": list(self.acceptable_answers),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReferenceLabel:
        return cls(
            query_id=str(data["query_id"]),
            answer=str(data["answer"]),
            acceptable_answers=tuple(str(x) for x in data.get("acceptable_answers", ())),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class TransformRecord:
    """Provenance for an episode edit or training transformation."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "params": dict(self.params),
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TransformRecord:
        return cls(
            name=str(data["name"]),
            params=dict(data.get("params") or {}),
            details=dict(data.get("details") or {}),
        )


@dataclass(frozen=True)
class SelectionCandidate:
    """A ranked demonstration and its retrieval score."""

    demo_id: str
    score: float
    rank: int
    source: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "demo_id": self.demo_id,
            "score": float(self.score),
            "rank": int(self.rank),
            "source": self.source,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelectionCandidate:
        return cls(
            demo_id=str(data["demo_id"]),
            score=float(data.get("score", 0.0)),
            rank=int(data.get("rank", 0)),
            source=str(data.get("source", "")),
            details=dict(data.get("details") or {}),
        )


@dataclass(frozen=True)
class SelectionResult:
    """Selected demonstrations and any shortfall."""

    demo_ids: tuple[str, ...]
    requested_k: int
    actual_k: int
    shortfall: int
    selector_name: str
    seed: int | None = None
    candidates: tuple[SelectionCandidate, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "demo_ids": list(self.demo_ids),
            "requested_k": self.requested_k,
            "actual_k": self.actual_k,
            "shortfall": self.shortfall,
            "selector_name": self.selector_name,
            "seed": self.seed,
            "candidates": [c.to_dict() for c in self.candidates],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class PromptConfig:
    """Prompt format, demonstration order, and input budgets."""

    format: Literal["single_turn_interleaved", "multi_turn_chat"] = "single_turn_interleaved"
    add_instruction: bool = True
    instruction: str = DEFAULT_PROMPT_INSTRUCTION
    demo_prefix: str = ""
    query_prefix: str = ""
    answer_prefix: str = "Answer: "
    separator: str = "\n\n"
    presentation_order: str = "as_selected"
    max_images: int | None = None
    max_chars: int | None = None
    max_estimated_tokens: int | None = None
    on_overflow: Literal["error"] = "error"

    def __post_init__(self) -> None:
        if self.format not in ("single_turn_interleaved", "multi_turn_chat"):
            raise ValueError(f"Unsupported prompt.format: {self.format!r}")
        if self.on_overflow != "error":
            raise ValueError(
                f"Silent truncation/dropping is disallowed; on_overflow must be 'error', got {self.on_overflow!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "add_instruction": self.add_instruction,
            "instruction": self.instruction,
            "demo_prefix": self.demo_prefix,
            "query_prefix": self.query_prefix,
            "answer_prefix": self.answer_prefix,
            "separator": self.separator,
            "presentation_order": self.presentation_order,
            "max_images": self.max_images,
            "max_chars": self.max_chars,
            "max_estimated_tokens": self.max_estimated_tokens,
            "on_overflow": self.on_overflow,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> PromptConfig:
        if not data:
            return cls()
        budget = data.get("budget") or {}
        return cls(
            format=data.get("format", "single_turn_interleaved"),
            add_instruction=bool(data.get("add_instruction", True)),
            instruction=str(data.get("instruction", DEFAULT_PROMPT_INSTRUCTION)),
            demo_prefix=str(data.get("demo_prefix", "")),
            query_prefix=str(data.get("query_prefix", "")),
            answer_prefix=str(data.get("answer_prefix", "Answer: ")),
            separator=str(data.get("separator", "\n\n")),
            presentation_order=str(data.get("presentation_order", "as_selected")),
            max_images=data.get("max_images", budget.get("max_images")),
            max_chars=data.get("max_chars", budget.get("max_chars")),
            max_estimated_tokens=data.get(
                "max_estimated_tokens", budget.get("max_estimated_tokens")
            ),
            on_overflow=data.get("on_overflow", budget.get("on_overflow", "error")),
        )


@dataclass(frozen=True)
class RenderedMessage:
    """An ordered sequence of parts for one message role."""

    role: Literal["system", "user", "assistant"]
    parts: tuple[ContentPart, ...]

    @property
    def text(self) -> str:
        return "".join(p.text for p in self.parts if p.type == "text" and p.text is not None)

    @property
    def image_paths(self) -> tuple[str, ...]:
        return tuple(p.image_path for p in self.parts if p.type == "image" and p.image_path)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "parts": [p.to_dict() for p in self.parts],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RenderedMessage:
        return cls(
            role=data["role"],
            parts=tuple(ContentPart.from_dict(p) for p in data["parts"]),
        )


@dataclass(frozen=True)
class RenderTrace:
    """Optional rendering details for inspection."""

    mode: Literal["summary", "sample", "full"]
    format: str
    instruction_added: bool
    num_demos: int
    num_images: int
    image_order: tuple[str, ...]
    char_count: int
    estimated_tokens: int
    part_provenance: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode,
            "format": self.format,
            "instruction_added": self.instruction_added,
            "num_demos": self.num_demos,
            "num_images": self.num_images,
            "image_order": list(self.image_order),
            "char_count": self.char_count,
            "estimated_tokens": self.estimated_tokens,
        }
        if self.part_provenance:
            out["part_provenance"] = list(self.part_provenance)
        return out


@dataclass(frozen=True)
class RenderedRequest:
    """Model input with explicit media order."""

    messages: tuple[RenderedMessage, ...]
    format: Literal["single_turn_interleaved", "multi_turn_chat"]
    request_fingerprint: str
    image_order: tuple[str, ...]
    trace: RenderTrace | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "messages": [m.to_dict() for m in self.messages],
            "format": self.format,
            "request_fingerprint": self.request_fingerprint,
            "image_order": list(self.image_order),
        }
        if self.trace is not None:
            out["trace"] = self.trace.to_dict()
        return out


@dataclass(frozen=True)
class Episode:
    """A frozen query, its ordered demonstrations, and the rendering settings."""

    episode_id: str
    query: Query
    demos: tuple[DemoRecord, ...]
    bank_version: str
    selector_name: str
    requested_k: int
    actual_k: int
    shortfall: int
    seed: int | None
    prompt_config: PromptConfig
    request_fingerprint: str
    episode_fingerprint: str
    version: int = 1
    parent_episode_id: str | None = None
    parent_fingerprint: str | None = None
    transforms: tuple[TransformRecord, ...] = ()
    candidates: tuple[SelectionCandidate, ...] = ()
    dataset_name: str | None = None
    native_index: str | int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def demo_ids(self) -> tuple[str, ...]:
        return tuple(d.id for d in self.demos)

    @property
    def selection_filters(self) -> dict[str, Any]:
        """Restore only filters that narrow the candidate pool."""
        filters = self.metadata.get("selection_filters", {})
        return {key: filters[key] for key in ("exclude_ids", "sources", "splits", "subsets") if key in filters}

    @property
    def binding_key(self) -> tuple[str, str]:
        ds = self.dataset_name or self.query.source or "default"
        idx = str(self.native_index) if self.native_index is not None else self.query.id
        return (ds, idx)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "query": self.query.to_dict(),
            "demos": [d.to_dict() for d in self.demos],
            "demo_ids": list(self.demo_ids),
            "bank_version": self.bank_version,
            "selector_name": self.selector_name,
            "requested_k": self.requested_k,
            "actual_k": self.actual_k,
            "shortfall": self.shortfall,
            "seed": self.seed,
            "prompt_config": self.prompt_config.to_dict(),
            "request_fingerprint": self.request_fingerprint,
            "episode_fingerprint": self.episode_fingerprint,
            "version": self.version,
            "parent_episode_id": self.parent_episode_id,
            "parent_fingerprint": self.parent_fingerprint,
            "transforms": [t.to_dict() for t in self.transforms],
            "candidates": [c.to_dict() for c in self.candidates],
            "dataset_name": self.dataset_name,
            "native_index": self.native_index,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Episode:
        return cls(
            episode_id=str(data["episode_id"]),
            query=Query.from_dict(data["query"]),
            demos=tuple(DemoRecord.from_dict(d) for d in data.get("demos", ())),
            bank_version=str(data.get("bank_version", "")),
            selector_name=str(data.get("selector_name", "manual")),
            requested_k=int(data.get("requested_k", len(data.get("demos", ())))),
            actual_k=int(data.get("actual_k", len(data.get("demos", ())))),
            shortfall=int(data.get("shortfall", 0)),
            seed=data.get("seed"),
            prompt_config=PromptConfig.from_dict(data.get("prompt_config")),
            request_fingerprint=str(data["request_fingerprint"]),
            episode_fingerprint=str(data["episode_fingerprint"]),
            version=int(data.get("version", 1)),
            parent_episode_id=data.get("parent_episode_id"),
            parent_fingerprint=data.get("parent_fingerprint"),
            transforms=tuple(TransformRecord.from_dict(t) for t in data.get("transforms", ())),
            candidates=tuple(SelectionCandidate.from_dict(c) for c in data.get("candidates", ())),
            dataset_name=data.get("dataset_name"),
            native_index=data.get("native_index"),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class BankSourceSpec:
    """Sampling and filtering settings for one source."""

    name: str
    path: str | None = None
    source_type: str = "jsonl"
    split: str | None = None
    subset: str | None = None
    ids: tuple[str, ...] | None = None
    count: int | None = None
    fraction: float | None = None
    ratio: float | None = None
    samples: tuple[Sample, ...] | None = None
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        specified = [
            name
            for name, val in (
                ("count", self.count),
                ("fraction", self.fraction),
                ("ratio", self.ratio),
            )
            if val is not None
        ]
        if len(specified) > 1:
            raise ValueError(
                f"Source {self.name!r} may specify at most one of count/fraction/ratio; got {specified}"
            )
        if self.count is not None and self.count < 0:
            raise ValueError(f"Source {self.name!r} count must be >= 0, got {self.count}")
        if self.fraction is not None and not (0.0 < self.fraction <= 1.0):
            raise ValueError(
                f"Source {self.name!r} fraction must be in (0, 1], got {self.fraction}"
            )
        if self.ratio is not None and self.ratio <= 0.0:
            raise ValueError(f"Source {self.name!r} ratio must be > 0, got {self.ratio}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "source_type": self.source_type,
            "split": self.split,
            "subset": self.subset,
            "ids": list(self.ids) if self.ids is not None else None,
            "count": self.count,
            "fraction": self.fraction,
            "ratio": self.ratio,
            "options": dict(self.options),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BankSourceSpec:
        unknown = set(data) - {f.name for f in fields(cls)} - {"type"}
        if unknown:
            raise ValueError(f"Unsupported bank source fields: {sorted(unknown)}")
        ids_raw = data.get("ids")
        samples = data.get("samples")
        return cls(
            name=str(data.get("name", data.get("path", "source"))),
            path=data.get("path"),
            source_type=str(data.get("source_type", data.get("type", "jsonl"))),
            split=data.get("split"),
            subset=data.get("subset"),
            ids=tuple(str(x) for x in ids_raw) if ids_raw is not None else None,
            count=data.get("count"),
            fraction=data.get("fraction"),
            ratio=data.get("ratio"),
            samples=tuple(
                s if isinstance(s, Sample) else Sample.from_dict(s) for s in samples
            ) if samples is not None else None,
            options=dict(data.get("options") or {}),
        )


@dataclass(frozen=True)
class BankSpec:
    """Sampling rules for a reproducible demonstration bank."""

    name: str
    sources: tuple[BankSourceSpec, ...]
    total_size: int | None = None
    seed: int = 42
    deduplicate: bool = True
    dedup_key: Literal["content", "input", "id"] = "content"
    group_isolation: bool = True
    exclude_ids: tuple[str, ...] = ()
    exclude_group_ids: tuple[str, ...] = ()
    num_workers: int = 1
    strict_shortfall: bool = False
    output_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "sources": [s.to_dict() for s in self.sources],
            "total_size": self.total_size,
            "seed": self.seed,
            "deduplicate": self.deduplicate,
            "dedup_key": self.dedup_key,
            "group_isolation": self.group_isolation,
            "exclude_ids": list(self.exclude_ids),
            "exclude_group_ids": list(self.exclude_group_ids),
            "num_workers": self.num_workers,
            "strict_shortfall": self.strict_shortfall,
            "output_dir": self.output_dir,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BankSpec:
        bank_fields = {f.name for f in fields(cls)}
        if "path" in data:
            if "sources" in data:
                raise ValueError("Use either bank.path or bank.sources.")
            source = {key: val for key, val in data.items() if key not in bank_fields}
            source["name"] = data.get("name", "default")
            data = {key: val for key, val in data.items() if key in bank_fields}
            data.setdefault("name", "bank")
            data["sources"] = [source]
        unknown = set(data) - bank_fields
        if unknown:
            raise ValueError(f"Unsupported bank fields: {sorted(unknown)}")
        sources = tuple(
            s if isinstance(s, BankSourceSpec) else BankSourceSpec.from_dict(s)
            for s in data.get("sources", ())
        )
        return cls(
            name=str(data.get("name", "demo_bank")),
            sources=sources,
            total_size=data.get("total_size"),
            seed=int(data.get("seed", 42)),
            deduplicate=bool(data.get("deduplicate", True)),
            dedup_key=data.get("dedup_key", "content"),
            group_isolation=bool(data.get("group_isolation", True)),
            exclude_ids=tuple(str(x) for x in data.get("exclude_ids", ())),
            exclude_group_ids=tuple(str(x) for x in data.get("exclude_group_ids", ())),
            num_workers=int(data.get("num_workers", 1)),
            strict_shortfall=bool(data.get("strict_shortfall", False)),
            output_dir=data.get("output_dir"),
        )


@dataclass(frozen=True)
class BankRef:
    """Bank identity, provenance, and optional storage paths."""

    bank_id: str
    version: str
    size: int
    source_counts: dict[str, int]
    shortfalls: dict[str, int]
    dedup_removed: int
    group_count: int
    path: str | None = None
    manifest_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bank_id": self.bank_id,
            "version": self.version,
            "size": self.size,
            "source_counts": dict(self.source_counts),
            "shortfalls": dict(self.shortfalls),
            "dedup_removed": self.dedup_removed,
            "group_count": self.group_count,
            "path": self.path,
            "manifest_path": self.manifest_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BankRef:
        return cls(
            bank_id=str(data["bank_id"]),
            version=str(data["version"]),
            size=int(data["size"]),
            source_counts=dict(data.get("source_counts") or {}),
            shortfalls=dict(data.get("shortfalls") or {}),
            dedup_removed=int(data.get("dedup_removed", 0)),
            group_count=int(data.get("group_count", 0)),
            path=data.get("path"),
            manifest_path=data.get("manifest_path"),
        )


@dataclass(frozen=True)
class BackendCapabilities:
    """Formats and modalities accepted by a backend."""

    supports_single_turn: bool = True
    supports_multi_turn: bool = False
    supports_images: bool = True
    supports_text: bool = True
    supports_batch_async: bool = False


@dataclass(frozen=True)
class PredictionRecord:
    """A prediction bound to an episode, rendered request, and inference run."""

    episode_id: str
    query_id: str
    episode_fingerprint: str
    request_fingerprint: str
    backend_name: str
    model_name: str
    prediction: str
    status: Literal["ok", "failed", "uncertain_timeout", "skipped"] = "ok"
    error: str | None = None
    latency_ms: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    raw_response: dict[str, Any] | None = None
    extra_records: dict[str, Any] | None = None
    trace: dict[str, Any] | None = None
    timestamp: str = ""
    inference_fingerprint: str = ""

    def matches_episode(self, episode: Episode) -> bool:
        return (
            self.episode_id == episode.episode_id
            and self.query_id == episode.query.id
            and self.episode_fingerprint == episode.episode_fingerprint
            and self.request_fingerprint == episode.request_fingerprint
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "episode_id": self.episode_id,
            "query_id": self.query_id,
            "episode_fingerprint": self.episode_fingerprint,
            "request_fingerprint": self.request_fingerprint,
            "backend_name": self.backend_name,
            "model_name": self.model_name,
            "prediction": self.prediction,
            "status": self.status,
            "error": self.error,
            "latency_ms": self.latency_ms,
            "usage": dict(self.usage),
            "timestamp": self.timestamp,
            "inference_fingerprint": self.inference_fingerprint,
        }
        if self.raw_response is not None:
            out["raw_response"] = self.raw_response
        if self.extra_records is not None:
            out["extra_records"] = self.extra_records
        if self.trace is not None:
            out["trace"] = self.trace
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PredictionRecord:
        return cls(
            episode_id=str(data["episode_id"]),
            query_id=str(data["query_id"]),
            episode_fingerprint=str(data["episode_fingerprint"]),
            request_fingerprint=str(data["request_fingerprint"]),
            backend_name=str(data.get("backend_name", "")),
            model_name=str(data.get("model_name", "")),
            prediction=str(data.get("prediction", "")),
            status=data.get("status", "ok"),
            error=data.get("error"),
            latency_ms=data.get("latency_ms"),
            usage=dict(data.get("usage") or {}),
            raw_response=data.get("raw_response"),
            extra_records=data.get("extra_records"),
            trace=data.get("trace"),
            timestamp=str(data.get("timestamp", "")),
            inference_fingerprint=str(data.get("inference_fingerprint", "")),
        )


@dataclass(frozen=True)
class ScoreRecord:
    """A score linked to its query and episode IDs."""

    episode_id: str
    query_id: str
    scorer_name: str
    score: float
    correct: bool
    prediction: str
    reference: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "query_id": self.query_id,
            "scorer_name": self.scorer_name,
            "score": float(self.score),
            "correct": bool(self.correct),
            "prediction": self.prediction,
            "reference": self.reference,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScoreRecord:
        return cls(
            episode_id=str(data["episode_id"]),
            query_id=str(data["query_id"]),
            scorer_name=str(data["scorer_name"]),
            score=float(data["score"]),
            correct=bool(data["correct"]),
            prediction=str(data["prediction"]),
            reference=str(data["reference"]),
            details=dict(data.get("details") or {}),
        )


@dataclass(frozen=True)
class EvalReport:
    """Aggregate scores and per-episode outcomes."""

    run_id: str
    scorer_name: str
    total: int
    scored: int
    correct: int
    accuracy: float
    mean_score: float
    missing_ids: tuple[str, ...] = ()
    duplicate_ids: tuple[str, ...] = ()
    failed_ids: tuple[str, ...] = ()
    uncertain_ids: tuple[str, ...] = ()
    per_item: tuple[ScoreRecord, ...] = ()
    metrics: dict[str, Any] = field(default_factory=dict)
    judge_status: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "scorer_name": self.scorer_name,
            "total": self.total,
            "scored": self.scored,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "mean_score": self.mean_score,
            "missing_ids": list(self.missing_ids),
            "duplicate_ids": list(self.duplicate_ids),
            "failed_ids": list(self.failed_ids),
            "uncertain_ids": list(self.uncertain_ids),
            "per_item": [r.to_dict() for r in self.per_item],
            "metrics": dict(self.metrics),
            "judge_status": self.judge_status,
        }


@dataclass(frozen=True)
class EpisodePlan:
    """A batch of frozen episodes for evaluation or replay."""

    plan_id: str
    bank_ref: BankRef
    episodes: tuple[Episode, ...]
    version: int = 1
    parent_plan_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "version": self.version,
            "parent_plan_id": self.parent_plan_id,
            "bank_ref": self.bank_ref.to_dict(),
            "episodes": [e.to_dict() for e in self.episodes],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodePlan:
        return cls(
            plan_id=str(data["plan_id"]),
            version=int(data.get("version", 1)),
            parent_plan_id=data.get("parent_plan_id"),
            bank_ref=BankRef.from_dict(data["bank_ref"]),
            episodes=tuple(Episode.from_dict(e) for e in data.get("episodes", ())),
            metadata=dict(data.get("metadata") or {}),
        )
