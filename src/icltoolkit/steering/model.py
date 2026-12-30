"""Scoped activation capture and intervention on decoder blocks."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from inspect import signature
from threading import RLock
from weakref import WeakKeyDictionary

import numpy as np

from ..core.exceptions import BackendCapabilityError
from .vector import SteeringVector, paired_direction

_LOCKS = WeakKeyDictionary()
_GUARD = RLock()
_PATHS = (
    "model.language_model.layers",
    "model.language_model.model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "model.layers",
    "transformer.h",
    "model.decoder.layers",
    "gpt_neox.layers",
    "layers",
)


def _torch():
    try:
        import torch
    except ImportError as error:
        raise ImportError("Install icltoolkit[steering] to run activation steering.") from error
    return torch


def _blocks(model, path):
    for name in (path,) if path else _PATHS:
        try:
            layers = model.get_submodule(name)
        except AttributeError:
            continue
        if isinstance(layers, (_torch().nn.ModuleList, _torch().nn.Sequential)) and len(layers):
            return name, layers
    raise BackendCapabilityError(
        "Set layer_path to the decoder ModuleList on a local PyTorch model."
    )


def _hidden(output):
    h = output[0] if isinstance(output, tuple) else output
    if not _torch().is_tensor(h) or h.ndim != 3 or not h.is_floating_point():
        raise BackendCapabilityError(
            "Expected a [batch, tokens, hidden] tensor or tensor-first tuple."
        )
    return h


def _last_positions(h, mask):
    torch = _torch()
    if mask is None:
        return torch.full((h.size(0),), h.size(1) - 1, device=h.device, dtype=torch.long)
    if mask.ndim != 2 or mask.size(0) != h.size(0) or not mask.any(dim=1).all():
        raise ValueError("Expected one nonempty attention mask per input.")
    if mask.size(1) != h.size(1):
        if not mask.all():
            raise ValueError("Pass unpadded inputs for models that expand image tokens internally.")
        return _last_positions(h, None)
    indices = torch.arange(h.size(1), device=h.device)
    return (indices * mask.to(h.device).bool()).amax(dim=1)


def _shift(h, v, strength, preserve_norm):
    torch = _torch()
    base = h.float()
    changed = base + strength * v
    if preserve_norm:
        old = base.norm(dim=-1, keepdim=True)
        new = changed.norm(dim=-1, keepdim=True)
        changed = torch.where(new > 0, changed * (old / new.clamp_min(1e-30)), base)
    return changed.to(h.dtype)


class SteeringModel:
    """Operate on caller-supplied model inputs without assuming a tokenizer or image layout."""

    def __init__(self, model, *, model_id: str, layer_path: str | None = None):
        if not isinstance(model, _torch().nn.Module):
            raise BackendCapabilityError("Steering requires direct access to a PyTorch model.")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("Provide a stable model_id including the checkpoint revision.")
        self.model, self.model_id = model, model_id
        self.layer_path, self.blocks = _blocks(model, layer_path)
        with _GUARD:
            self._lock = _LOCKS.setdefault(model, RLock())

    def _targets(self, layers, site):
        if site not in ("block", "mlp"):
            raise ValueError("site must be block or mlp.")
        ids = tuple(range(len(self.blocks))) if layers is None else tuple(layers)
        if (
            not ids
            or any(type(i) is not int or not 0 <= i < len(self.blocks) for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(f"Use distinct decoder indices in [0, {len(self.blocks)-1}].")
        modules = {}
        for i in ids:
            module = self.blocks[i] if site == "block" else getattr(self.blocks[i], "mlp", None)
            if not isinstance(module, _torch().nn.Module):
                raise BackendCapabilityError(f"Layer {i} has no mlp module. Try site='block'.")
            modules[i] = module
        if len(set(modules.values())) != len(ids):
            raise BackendCapabilityError("Shared decoder blocks require a custom adapter.")
        return modules

    @contextmanager
    def _scope(self):
        with self._lock, _torch().inference_mode(), ExitStack() as stack:
            states = [(m, m.training) for m in self.model.modules()]
            try:
                self.model.eval()
                yield stack
            finally:
                for module, state in states:
                    module.training = state

    def capture(self, inputs, *, layers=None, site="block"):
        """Collect the last unmasked token for each batch item as [batch, layers, hidden]."""
        torch = _torch()
        modules = self._targets(layers, site)
        states = {}
        positions = {}

        def hook(i):
            def capture_state(module, args, out):
                h = _hidden(out)
                key = (h.device, h.shape[:2])
                if key not in positions:
                    positions[key] = _last_positions(h, inputs.get("attention_mask"))
                pos = positions[key]
                if i in states:
                    raise BackendCapabilityError("A target ran more than once during extraction.")
                states[i] = h[torch.arange(h.size(0), device=h.device), pos].detach().float()

            return capture_state

        with self._scope() as stack:
            for i, module in modules.items():
                stack.callback(module.register_forward_hook(hook(i)).remove)
            # Avoid allocating [batch, all image tokens, vocabulary] logits during capture.
            options = dict(inputs)
            try:
                parameters = signature(self.model.forward).parameters
            except (ValueError, TypeError):
                parameters = {}
            for key in ("logits_to_keep", "num_logits_to_keep"):
                if key in parameters and "labels" not in options:
                    options.setdefault(key, 1)
                    break
            self.model(**options)
            if states.keys() != modules.keys():
                raise BackendCapabilityError("The forward pass skipped one or more target layers.")
            return torch.stack([states[i].cpu() for i in modules], dim=1).numpy()

    def task_vector(self, prompts, *, layer: int) -> SteeringVector:
        """Average final prompt-token states from demonstrations ending in dummy queries."""
        total = None
        count = 0
        for inputs in prompts:
            states = self.capture(inputs, layers=[layer])
            sums = states.sum(axis=0, dtype=np.float64)
            total = sums if total is None else total + sums
            count += len(states)
        if not count:
            raise ValueError("Provide at least one demonstration prompt with an independent probe.")
        return SteeringVector(
            "task_vector", self.model_id, self.layer_path, (layer,), "block", total / count, count
        )

    def in_context_vector(
        self, pairs, *, layers=None, site="mlp", reduction="pca"
    ) -> SteeringVector:
        """Each pair contains independently encoded source and target inputs."""
        ids = tuple(self._targets(layers, site))
        differences = []
        for x, y in pairs:
            source = self.capture(x, layers=ids, site=site)
            target = self.capture(y, layers=ids, site=site)
            if target.shape != source.shape:
                raise ValueError("Source and target batch shapes must match.")
            differences.extend(target - source)
        direction = paired_direction(differences, reduction=reduction)
        method = "icv" if reduction == "pca" else "mean_difference"
        return SteeringVector(
            method, self.model_id, self.layer_path, ids, site, direction, len(differences)
        )

    def validate(self, vector):
        if vector.model_id != self.model_id or vector.layer_path != self.layer_path:
            raise ValueError("Vector and model identities or layer paths do not match.")
        return self._targets(vector.layers, vector.site)

    @contextmanager
    def apply(
        self,
        vector: SteeringVector | None,
        *,
        strength: float = 1.0,
        preserve_norm: bool = True,
        attention_mask=None,
    ):
        """Scope one forward or generate call. Task patches stay at the prompt boundary."""
        torch = _torch()
        if type(strength) not in (float, int) or not np.isfinite(strength):
            raise ValueError("strength must be finite.")
        if type(preserve_norm) is not bool:
            raise ValueError("preserve_norm must be a boolean.")
        targets = self.validate(vector) if vector is not None else {}
        seen = set()

        def hook(i, row):
            v = None
            prompt_len = None
            positions = None

            def patch(module, args, out):
                nonlocal v, prompt_len, positions
                h = _hidden(out)
                if h.size(-1) != len(row):
                    raise ValueError("Vector width does not match the decoder.")
                seen.add(i)
                if v is None or h.device != v.device:
                    v = torch.tensor(row, device=h.device, dtype=torch.float32)
                if vector.method == "task_vector":
                    if prompt_len is None:
                        prompt_len = h.size(1)
                        positions = _last_positions(h, attention_mask)
                    elif h.size(1) <= prompt_len:
                        # Cached decoding only supplies the new tokens.
                        return out
                    indices = torch.arange(h.size(0), device=h.device)
                    changed = h.clone()
                    old = h[indices, positions].float()
                    changed[indices, positions] = torch.lerp(old, v, strength).to(h.dtype)
                else:
                    changed = _shift(h, v, strength, preserve_norm)
                return (changed, *out[1:]) if isinstance(out, tuple) else changed

            return patch

        with self._scope() as stack:
            if strength and vector is not None:
                for (i, module), row in zip(targets.items(), vector.values):
                    stack.callback(module.register_forward_hook(hook(i, row)).remove)
            yield self.model
            if strength and seen != targets.keys():
                raise BackendCapabilityError("A requested steering layer was not reached.")
