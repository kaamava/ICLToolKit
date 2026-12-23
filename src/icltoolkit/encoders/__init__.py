"""Text and image encoders with lazy vision imports."""

from .cache import EmbeddingCache
from .text import (
    CLIPTextEncoder,
    HashTextEncoder,
    HFTextEncoder,
    SentenceTransformerTextEncoder,
    TfidfTextEncoder,
)

DEFAULT_IMAGE_ENCODER_MODEL = "openai/clip-vit-large-patch14"


def get_image_encoder(name: str = "clip", **kwargs):
    """Load image encoders only when requested."""
    from . import image as _image_mod  # noqa: F401
    from ..core.registry import default_registry

    return default_registry.create("image_encoder", name, **kwargs)


def get_text_encoder(name: str = "hash", **kwargs):
    from ..core.registry import default_registry

    return default_registry.create("text_encoder", name, **kwargs)


__all__ = [
    "CLIPTextEncoder",
    "DEFAULT_IMAGE_ENCODER_MODEL",
    "EmbeddingCache",
    "HFTextEncoder",
    "HashTextEncoder",
    "SentenceTransformerTextEncoder",
    "TfidfTextEncoder",
    "get_image_encoder",
    "get_text_encoder",
]
