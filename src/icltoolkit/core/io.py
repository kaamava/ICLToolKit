from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def archive_results(manifest: Path, files: Iterable[Path]) -> Path:
    """Preserve the previous run before publishing a new one."""
    root = ensure_dir(manifest.parent / ".history")
    archive = Path(tempfile.mkdtemp(prefix="run_", dir=root))
    for path in files:
        if path.is_file():
            shutil.copy2(path, archive / path.name)
    # Legacy manifests may contain expanded headers.
    from .config import redact_secrets

    previous = read_json(manifest)
    if previous.get("config"):
        previous["config"] = redact_secrets(previous["config"])
    if previous.get("result_file"):
        previous["result_file"] = str(archive / Path(previous["result_file"]).name)
    write_json(archive / manifest.name, previous)
    return archive


def atomic_write_text(path: str | Path, content: str, encoding: str = "utf-8") -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return target


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: str | Path, data: Any, *, indent: int = 2) -> Path:
    text = json.dumps(data, ensure_ascii=False, indent=indent, sort_keys=False) + "\n"
    return atomic_write_text(path, text)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    content = ("\n".join(lines) + "\n") if lines else ""
    return atomic_write_text(path, content)


def append_jsonl(path: str | Path, row: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
    return target


def read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML config {path} must define a mapping at top level.")
    return data


def write_yaml(path: str | Path, data: dict[str, Any]) -> Path:
    content = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    return atomic_write_text(path, content)


def resolve_data_path(raw_path: str, *, base_dir: Path | None = None) -> Path:
    """Resolve sample URLs, absolute paths, and recipe-relative paths."""
    if raw_path.startswith("sample://"):
        from ..sample_data import get_sample_path

        rel = raw_path[len("sample://") :].lstrip("/")
        return get_sample_path(rel)
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        return p
    if base_dir is not None:
        candidate = (base_dir / p).resolve()
        if candidate.exists():
            return candidate
    cwd_candidate = p.resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    if base_dir is not None:
        return (base_dir / p).resolve()
    return cwd_candidate
