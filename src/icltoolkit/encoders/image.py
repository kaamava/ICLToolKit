from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..core.fingerprint import fingerprint
from ..core.registry import default_registry

DEFAULT_IMAGE_ENCODER_MODEL = "openai/clip-vit-large-patch14"


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (mat / norms).astype(np.float32)


class HistogramImageEncoder:
    """Combine RGB histograms with a configurable grid of spatial color features."""

    def __init__(self, *, bins: int = 16, grid: int = 4) -> None:
        self.bins = int(bins)
        self.grid = int(grid)

    @property
    def name(self) -> str:
        return "histogram_image"

    @property
    def fingerprint(self) -> str:
        return fingerprint(
            {"encoder": self.name, "bins": self.bins, "grid": self.grid},
            prefix="img_",
            length=16,
        )

    def encode_images(self, image_paths: Sequence[str]) -> np.ndarray:
        from PIL import Image

        dim = self.bins * 3 + (self.grid * self.grid * 3)
        if not image_paths:
            return np.zeros((0, dim), dtype=np.float32)
        rows: list[np.ndarray] = []
        for path in image_paths:
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                arr = np.asarray(rgb, dtype=np.float32)
                hists = []
                for c in range(3):
                    h, _ = np.histogram(arr[:, :, c], bins=self.bins, range=(0.0, 256.0))
                    hists.append(h.astype(np.float32) / max(1.0, float(h.sum())))
                small = np.asarray(
                    rgb.resize((self.grid, self.grid)), dtype=np.float32
                ).reshape(-1) / 255.0
                feat = np.concatenate(hists + [small], axis=0)
                rows.append(feat)
        return _l2_normalize(np.stack(rows, axis=0))


class CLIPImageEncoder:
    """Load CLIP weights on the first image request."""

    def __init__(
        self,
        model_name: str = DEFAULT_IMAGE_ENCODER_MODEL,
        *,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = int(batch_size)
        self._processor = None
        self._model = None
        self._device: str = "cpu"

    @property
    def name(self) -> str:
        return f"clip_image:{self.model_name}"

    @property
    def fingerprint(self) -> str:
        return fingerprint({"encoder": "clip_image", "model": self.model_name}, prefix="img_", length=16)

    def _load(self):
        if self._model is None:
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor
            except ImportError as exc:
                raise ImportError(
                    "torch and transformers are required for CLIPImageEncoder. "
                    "Install with `pip install 'icltoolkit[vision]'`."
                ) from exc
            self._device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            self._model = CLIPModel.from_pretrained(self.model_name).to(self._device)
            self._model.eval()
        return self._processor, self._model

    def encode_images(self, image_paths: Sequence[str]) -> np.ndarray:
        import torch
        from PIL import Image

        processor, model = self._load()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(image_paths), self.batch_size):
                batch_paths = image_paths[start : start + self.batch_size]
                imgs = [Image.open(p).convert("RGB") for p in batch_paths]
                try:
                    inputs = processor(images=imgs, return_tensors="pt").to(self._device)
                    feats = model.get_image_features(**inputs)
                    chunks.append(feats.cpu().numpy())
                finally:
                    for im in imgs:
                        im.close()
        mat = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)
        return _l2_normalize(mat)


default_registry.register("image_encoder", "histogram", HistogramImageEncoder)
default_registry.register("image_encoder", "histogram_image", HistogramImageEncoder)
default_registry.register("image_encoder", "clip", CLIPImageEncoder)
default_registry.register("image_encoder", "clip_image", CLIPImageEncoder)
