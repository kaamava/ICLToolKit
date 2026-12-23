from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

from .exceptions import ConfigError
from .io import read_yaml, resolve_data_path

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def expand_env_vars(value: Any) -> Any:
    """Expand ${VAR} and ${VAR:-default} in nested configuration values."""
    if isinstance(value, str):

        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default = match.group(2)
            env_val = os.environ.get(var_name)
            if env_val is not None:
                return env_val
            if default is not None:
                return default
            return match.group(0)

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [expand_env_vars(item) for item in value]
    if isinstance(value, dict):
        return {k: expand_env_vars(v) for k, v in value.items()}
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a recipe and retain its directory for relative paths."""
    cfg_path = Path(path).resolve()
    if not cfg_path.exists():
        raise ConfigError(f"Config file not found: {cfg_path}")
    raw = read_yaml(cfg_path)
    cfg = expand_env_vars(copy.deepcopy(raw))
    cfg["_config_dir"] = str(cfg_path.parent)
    cfg["_config_path"] = str(cfg_path)
    return cfg


def resolve_config_path(raw_path: str, cfg: dict[str, Any] | None = None) -> Path:
    base_dir = Path(cfg["_config_dir"]) if cfg and cfg.get("_config_dir") else None
    return resolve_data_path(raw_path, base_dir=base_dir)


_SAFE_BACKEND_FIELDS = frozenset(
    {
        "type",
        "backend",
        "model",
        "model_name",
        "revision",
        "temperature",
        "max_tokens",
        "timeout",
        "max_retries",
        "concurrency",
        "idempotent",
        "api_key_env",
        "strategy",
        "supports_images",
        "supports_multi_turn",
    }
)


def redact_secrets(obj: Any) -> Any:
    """Keep only approved backend settings in persisted snapshots."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key = re.sub("[^a-z0-9]", "", str(k).lower())
            if key in ("backend", "judgebackend") and isinstance(v, dict):
                out[k] = redact_secrets({n: x for n, x in v.items() if n in _SAFE_BACKEND_FIELDS})
            elif key.endswith("headers") or key in ("extrabody", "baseurl", "apibase", "endpoint"):
                out[k] = "***REDACTED***"
            elif (
                key == "apikeyenv"
                and isinstance(v, str)
                and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", v)
            ):
                out[k] = v
            elif key != "maxtokens" and any(
                marker in key
                for marker in (
                    "apikey",
                    "secret",
                    "token",
                    "password",
                    "authorization",
                    "cookie",
                    "credential",
                )
            ):
                out[k] = "***REDACTED***"
            else:
                out[k] = redact_secrets(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [redact_secrets(x) for x in obj]
    return obj
