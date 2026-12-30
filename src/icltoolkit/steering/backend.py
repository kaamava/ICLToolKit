"""Hugging Face decoder backend with optional activation steering."""

from __future__ import annotations

import math
from copy import copy
from pathlib import Path
from uuid import uuid4

from ..core.exceptions import BackendCapabilityError, ConfigError, StalePredictionError
from ..core.fingerprint import fingerprint
from ..core.inference import backend_fingerprint, inference_fingerprint
from ..core.types import BackendCapabilities, ContentPart, PredictionRecord, PromptConfig, Query
from ..prompts.renderer import PromptRenderer
from .model import SteeringModel, _torch
from .vector import SteeringVector


def _checkpoint_id(path, model, revision):
    folder = Path(path)
    commit = getattr(model.config, "_commit_hash", None) or revision
    if folder.is_dir():
        # Local checkpoints may be replaced in place between experiments.
        files = sorted(
            (p.name, p.stat().st_size, p.stat().st_mtime_ns)
            for p in folder.iterdir()
            if p.is_file() and p.suffix in (".json", ".safetensors", ".bin", ".model", ".jinja")
        )
        commit = fingerprint([commit, files], length=32)
        path = folder.name
    return f"{path}@{commit or 'default'}"


def _image(path):
    from PIL import Image

    with Image.open(path) as image:
        return image.convert("RGB")


class SteeringBackend:
    """Adapt a decoder-only model to Session, including single-example multimodal inputs."""

    name = "hf_steering"

    def __init__(
        self,
        model,
        processor,
        *,
        model_id: str,
        layer_path=None,
        vision=False,
        chat=True,
        max_new_tokens=32,
        input_adapter=None,
    ):
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ConfigError("max_new_tokens must be a positive integer.")
        if type(vision) is not bool or type(chat) is not bool:
            raise ConfigError("vision and chat must be boolean.")
        if vision and not chat and input_adapter is None:
            raise ConfigError("Vision inputs require a chat template or an input_adapter.")
        self.engine = SteeringModel(model, model_id=model_id, layer_path=layer_path)
        self.model_name = model_id
        self.processor = processor
        self.input_adapter = input_adapter
        # An opaque input function can change tokenization independently of the model.
        self._adapter_id = uuid4().hex if input_adapter is not None else None
        self.vision, self.chat = vision, chat
        self.capabilities = BackendCapabilities(
            supports_multi_turn=chat or input_adapter is not None, supports_images=vision
        )
        self.max_new_tokens = max_new_tokens
        self.vector = None
        self.strength = 1.0
        self.preserve_norm = True

    @classmethod
    def from_internvl_chat(cls, model, tokenizer, *, model_id, tile_loader=None, **options):
        """Use an already loaded InternVLChat checkpoint with a generation-capable language model."""
        from .internvl import InternVLChatInputs

        adapter = InternVLChatInputs(model, tokenizer, tile_loader=tile_loader)
        return cls(
            model.language_model,
            tokenizer,
            model_id=model_id,
            vision=True,
            input_adapter=adapter,
            **options,
        )

    @classmethod
    def from_pretrained(
        cls,
        model,
        *,
        device="cpu",
        vision=False,
        revision=None,
        local_files_only=False,
        vector_path=None,
        strength=1.0,
        preserve_norm=True,
        **kwargs,
    ):
        _torch()
        import transformers as hf

        if not model or str(model).startswith("${"):
            raise ConfigError(f"Set a model checkpoint or local model path for {model!r}.")
        opts = dict(revision=revision, local_files_only=local_files_only, trust_remote_code=False)
        if vision:
            raw, _ = hf.PretrainedConfig.get_config_dict(
                model, revision=revision, local_files_only=local_files_only
            )
            if raw.get("model_type") == "internvl_chat":
                raise ConfigError(
                    "Use an InternVL HF checkpoint or SteeringBackend.from_internvl_chat "
                    "with a caller-loaded model and tokenizer."
                )
            loader = getattr(hf, "AutoModelForImageTextToText", None)
            if loader is None:
                raise ConfigError(
                    "Install a Transformers version with AutoModelForImageTextToText."
                )
            processor = hf.AutoProcessor.from_pretrained(model, **opts)
        else:
            loader = hf.AutoModelForCausalLM
            processor = hf.AutoTokenizer.from_pretrained(model, **opts)
        # Fused hub kernels may bypass the PyTorch modules targeted by hooks.
        if hasattr(hf.PreTrainedModel, "set_use_kernels"):
            opts["use_kernels"] = False
        dtype_key = "dtype" if int(hf.__version__.split(".")[0]) >= 5 else "torch_dtype"
        network = loader.from_pretrained(model, **{dtype_key: "auto"}, **opts).to(device).eval()
        backend = cls(
            network,
            processor,
            model_id=_checkpoint_id(model, network, revision),
            vision=vision,
            **kwargs,
        )
        if vector_path is not None:
            return backend.with_vector(
                SteeringVector.load(vector_path), strength=strength, preserve_norm=preserve_norm
            )
        return backend

    def with_vector(self, vector: SteeringVector, *, strength=1.0, preserve_norm=True):
        self.engine.validate(vector)
        if (
            type(strength) not in (float, int)
            or not math.isfinite(strength)
            or type(preserve_norm) is not bool
        ):
            raise ConfigError("Use finite strength and boolean preserve_norm.")
        backend = copy(self)
        backend.vector = vector
        backend.strength = float(strength)
        backend.preserve_norm = preserve_norm
        return backend

    def architecture(self):
        """Describe the decoder and expose hybrid attention layouts for layer selection."""
        model = self.engine.model
        cfg = getattr(model, "config", None)
        text = getattr(cfg, "text_config", cfg)
        types = list(getattr(text, "layer_types", None) or [])
        return {
            "model_class": type(model).__name__,
            "processor": type(self.processor).__name__,
            "layer_path": self.engine.layer_path,
            "decoder_layers": len(self.engine.blocks),
            "layer_types": types,
            "first_full_attention": (
                types.index("full_attention") if "full_attention" in types else None
            ),
        }

    def cache_identity(self):
        return {
            "model_id": self.model_name,
            "model_class": type(self.engine.model).__name__,
            "processor_class": type(self.processor).__name__,
            "layer_path": self.engine.layer_path,
            "chat": self.chat,
            "vision": self.vision,
            "max_new_tokens": self.max_new_tokens,
            "vector": self.vector.fingerprint if self.vector is not None else None,
            "strength": self.strength,
            "preserve_norm": self.preserve_norm,
            "adapter": self._adapter_id,
            "template": fingerprint(getattr(self.processor, "chat_template", None)),
        }

    def encode(self, rendered):
        if rendered.image_order and not self.vision:
            raise BackendCapabilityError("Set vision=True and provide a multimodal processor.")
        if self.input_adapter is not None:
            return self.input_adapter(rendered)
        if not self.chat:
            if len(rendered.messages) != 1:
                raise BackendCapabilityError("Multi-turn inputs require a chat template.")
            inputs = self.processor(rendered.messages[0].text, return_tensors="pt")
        else:
            messages = []
            images = []
            for msg in rendered.messages:
                content = msg.text
                if self.vision:
                    content = []
                    for part in msg.parts:
                        if part.type == "image":
                            images.append(_image(part.image_path))
                            content.append({"type": "image"})
                        else:
                            content.append({"type": "text", "text": part.text})
                messages.append({"role": msg.role, "content": content})
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            extra = {"images": images} if images else {}
            inputs = self.processor(
                text=prompt, return_tensors="pt", add_special_tokens=False, **extra
            )
            grid = inputs.get("image_grid_thw")
            if grid is not None and len(grid) != len(images):
                raise BackendCapabilityError("Image grid count does not match the rendered prompt.")
            if images and not any(
                key in inputs for key in ("pixel_values", "images", "image_embeds")
            ):
                raise BackendCapabilityError("Processor dropped images. Provide an input_adapter.")
        torch = _torch()
        parameter = next(self.engine.model.parameters())
        return {
            k: v.to(
                device=parameter.device,
                dtype=parameter.dtype if torch.is_floating_point(v) else v.dtype,
            )
            for k, v in inputs.items()
        }

    def fit(
        self, bank, *, demo_ids, method="icv", layers=None, site=None, probes=(), prompt_config=None
    ):
        """Fit on a fixed bank subset with no evaluation labels or evaluation prompts."""
        if isinstance(demo_ids, str) or not demo_ids or len(set(demo_ids)) != len(demo_ids):
            raise ConfigError("Provide distinct training demonstration IDs.")
        demos = tuple(bank.get(i) for i in demo_ids)
        if any(not d.answer.strip() for d in demos):
            raise ConfigError("Steering requires labeled training demonstrations.")
        cfg = prompt_config or PromptConfig()
        renderer = PromptRenderer()

        def encode(query, context=()):
            return self.encode(renderer.render(query, context, cfg))

        if method == "task_vector":
            if not layers or len(layers) != 1 or site not in (None, "block"):
                raise ConfigError("task_vector requires one block layer.")
            if not probes or any(not isinstance(q, Query) for q in probes):
                raise ConfigError("Provide independent label-free probe queries.")
            vector = self.engine.task_vector((encode(q, demos) for q in probes), layer=layers[0])
            vector = vector.bind(probes)
        elif method in ("icv", "mean_difference"):
            if probes:
                raise ConfigError("Only task_vector accepts probes.")

            def pairs():
                for demo in demos:
                    x = Query(
                        id=demo.id, parts=demo.parts, choices=demo.choices, task_type=demo.task_type
                    )
                    y = Query(id=demo.id, parts=(ContentPart.from_text(demo.answer),))
                    yield encode(x), encode(y)

            vector = self.engine.in_context_vector(
                pairs(),
                layers=layers,
                site=site or "mlp",
                reduction="pca" if method == "icv" else "mean",
            )
        else:
            raise ConfigError("Choose task_vector, icv or mean_difference.")
        components = bank.view().resources.components()
        used = {components[d.id] for d in demos}
        return vector.bind(d for d in bank if components[d.id] in used)

    def generate(self, episode, rendered):
        if episode.request_fingerprint != rendered.request_fingerprint:
            raise StalePredictionError("Rendered input differs from the saved episode.")
        if self.vector is not None:
            self.vector.check_queries([episode.query])
        inputs = self.encode(rendered)
        ids = inputs.get("input_ids")
        prompt = ids if ids is not None else inputs.get("inputs_embeds")
        if prompt is None or prompt.ndim != (2 if ids is not None else 3) or prompt.size(0) != 1:
            raise BackendCapabilityError(
                "Expected one decoder-only prompt with input_ids or inputs_embeds."
            )
        first_token = {}

        def record_first(module, args, output):
            if first_token or not hasattr(output, "logits"):
                return
            logits = output.logits[0, -1].float()
            probability, index = logits.softmax(dim=-1).max(dim=-1)
            if not probability.isfinite():
                raise BackendCapabilityError("Non-finite next-token probabilities.")
            first_token.update(top_id=index.item(), top_probability=probability.item())

        with self.engine.apply(
            self.vector,
            strength=self.strength,
            preserve_norm=self.preserve_norm,
            attention_mask=inputs.get("attention_mask"),
        ) as model:
            with model.register_forward_hook(record_first):
                output = model.generate(
                    **inputs,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=self.max_new_tokens,
                    return_dict_in_generate=False,
                )
        if ids is not None and not _torch().equal(output[0, : ids.size(1)], ids[0]):
            raise BackendCapabilityError(
                "Expected generated sequences prefixed by the input tokens."
            )
        # With only inputs_embeds, HF generation returns just the new token IDs.
        offset = ids.size(1) if ids is not None else 0
        tokens = output[0, offset:].tolist()
        if len(tokens) > self.max_new_tokens:
            raise BackendCapabilityError("Unexpected generation prefix for embedded inputs.")
        decoder = getattr(self.processor, "tokenizer", self.processor)
        answer = decoder.decode(tokens, skip_special_tokens=True).strip()
        return PredictionRecord(
            episode_id=episode.episode_id,
            query_id=episode.query.id,
            episode_fingerprint=episode.episode_fingerprint,
            request_fingerprint=episode.request_fingerprint,
            backend_name=self.name,
            model_name=self.model_name,
            prediction=answer,
            status="ok" if answer else "failed",
            error=None if answer else "Empty generation",
            inference_fingerprint=inference_fingerprint(
                backend_fingerprint(self), episode, rendered
            ),
            usage={"prompt_tokens": prompt.size(1), "completion_tokens": len(tokens)},
            extra_records={"steering": self.cache_identity(), "first_token": first_token},
            trace=rendered.trace.to_dict() if rendered.trace else None,
        )
