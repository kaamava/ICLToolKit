"""Bridge for a caller-loaded OpenGVLab InternVLChat model."""

from __future__ import annotations

import numpy as np

from ..core.exceptions import BackendCapabilityError
from .model import _torch


class InternVLChatInputs:
    """Prepare visual embeddings for the native language decoder without invoking chat()."""

    def __init__(self, model, tokenizer, tile_loader=None):
        if not hasattr(model, "language_model") or not callable(
            getattr(model, "extract_feature", None)
        ):
            raise BackendCapabilityError(
                "Expected InternVLChat with language_model and extract_feature."
            )
        if model.training:
            raise ValueError("Call model.eval() before attaching InternVLChat.")
        self.model, self.tokenizer = model, tokenizer
        self.tile_loader = tile_loader or self._single_tile
        self.num_tokens = int(model.num_image_token)
        self.image_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        if self.num_tokens < 1 or self.image_id in (None, getattr(tokenizer, "unk_token_id", None)):
            raise BackendCapabilityError("The tokenizer must define <IMG_CONTEXT>.")

    def _single_tile(self, path):
        from PIL import Image

        config = self.model.config
        size = getattr(config, "force_image_size", None) or config.vision_config.image_size
        if isinstance(size, int):
            size = (size, size)
        with Image.open(path) as im:
            image = im.convert("RGB").resize(tuple(size), Image.Resampling.BICUBIC)
            data = np.asarray(image, dtype=np.float32) / 255.0
        data = (data - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        return _torch().from_numpy(data.transpose(2, 0, 1)).unsqueeze(0)

    def _prompt(self, messages):
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        template = getattr(self.model, "conv_template", None)
        if template is None:
            raise BackendCapabilityError(
                "InternVLChat needs a tokenizer or model conversation template."
            )
        conv = template.copy()
        for message in messages:
            role = message["role"]
            if role == "system":
                conv.system_message = message["content"]
            else:
                conv.append_message(conv.roles[int(role == "assistant")], message["content"])
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt()

    def __call__(self, rendered):
        torch = _torch()
        messages, images = [], []
        for msg in rendered.messages:
            content = []
            for part in msg.parts:
                if part.type == "text":
                    content.append(part.text)
                    continue
                pixels = self.tile_loader(part.image_path)
                if (
                    not torch.is_tensor(pixels)
                    or pixels.ndim != 4
                    or not pixels.size(0)
                    or pixels.size(1) != 3
                ):
                    raise ValueError("tile_loader must return [tiles, 3, height, width].")
                images.append(pixels)
                content.append(
                    "<img>" + "<IMG_CONTEXT>" * (self.num_tokens * len(pixels)) + "</img>\n"
                )
            messages.append({"role": msg.role, "content": "".join(content)})
        encoded = self.tokenizer(
            self._prompt(messages), return_tensors="pt", add_special_tokens=False
        )
        embed = self.model.language_model.get_input_embeddings()
        ids = encoded["input_ids"].to(embed.weight.device)
        mask = encoded["attention_mask"].to(ids.device)
        selected = ids == self.image_id
        if selected.sum().item() != sum(len(x) for x in images) * self.num_tokens:
            raise BackendCapabilityError("InternVL image placeholders do not match the tile count.")
        if not images:
            return {"input_ids": ids, "attention_mask": mask}
        with torch.inference_mode():
            visual = next(self.model.vision_model.parameters())
            pixels = torch.cat(images).to(device=visual.device, dtype=visual.dtype)
            features = self.model.extract_feature(pixels)
            embeddings = embed(ids).clone()
            if features.ndim != 3 or features.shape != (
                len(pixels),
                self.num_tokens,
                embeddings.shape[-1],
            ):
                raise BackendCapabilityError(
                    "Unexpected InternVL projected image feature dimensions."
                )
            embeddings[selected] = features.flatten(0, 1).to(embeddings)
        return {"inputs_embeds": embeddings, "attention_mask": mask}
