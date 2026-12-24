from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..core.fingerprint import fingerprint
from ..core.io import read_json, write_json
from ..core.registry import default_registry

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def _tokenize(text: str, *, include_bigrams: bool = True) -> list[str]:
    base = [tok.lower() for tok in _TOKEN_RE.findall(text or "")]
    if not include_bigrams or len(base) < 2:
        return base
    bigrams = [f"{base[i]}_{base[i + 1]}" for i in range(len(base) - 1)]
    return base + bigrams


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (mat / norms).astype(np.float32)


class HashTextEncoder:
    """Deterministic text embeddings using feature hashing."""

    def __init__(self, *, dim: int = 512, include_bigrams: bool = True) -> None:
        self.dim = int(dim)
        self.include_bigrams = bool(include_bigrams)

    @property
    def name(self) -> str:
        return "hash_text"

    @property
    def fingerprint(self) -> str:
        return fingerprint(
            {"encoder": self.name, "dim": self.dim, "include_bigrams": self.include_bigrams},
            prefix="txt_",
            length=16,
        )

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            counts = Counter(_tokenize(text, include_bigrams=self.include_bigrams))
            for tok, cnt in counts.items():
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.dim
                sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign * (1.0 + math.log(cnt))
        return _l2_normalize(mat)


class TfidfTextEncoder:
    """Fit only on eligible demonstrations and reuse a corpus-specific vocabulary."""

    def __init__(self, *, dim: int = 1024, include_bigrams: bool = True) -> None:
        self.dim = int(dim)
        self.include_bigrams = bool(include_bigrams)
        if self.dim <= 0:
            raise ValueError("TF-IDF dimension must be positive.")
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._corpus_key: str | None = None
        self._fingerprint = "tfidf_unfitted"

    @property
    def name(self) -> str:
        return "tfidf_text"

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def fit(self, corpus: Sequence[str], *, cache_dir: Path | None = None) -> TfidfTextEncoder:
        key = fingerprint([self.name, 1, self.dim, self.include_bigrams, list(corpus)], length=32)
        path = Path(cache_dir) / "text" / f"{key}.tfidf.json" if cache_dir else None
        if key == self._corpus_key and (path is None or path.is_file()):
            return self
        if path and path.is_file():
            state = read_json(path)
            if state.get("corpus") != key:
                raise ValueError("Cached TF-IDF corpus mismatch.")
            tokens, weights = state["tokens"], state["idf"]
        else:
            df: Counter[str] = Counter()
            for doc in corpus:
                df.update(set(_tokenize(doc, include_bigrams=self.include_bigrams)))
            tokens = sorted(df, key=lambda t: (-df[t], t))[:self.dim]
            weights = [math.log((1 + len(corpus)) / (1 + df[t])) + 1 for t in tokens]
        if not tokens or len(tokens) != len(set(tokens)) or len(tokens) != len(weights):
            raise ValueError("TF-IDF needs a nonempty vocabulary and one IDF per token.")
        idf = np.asarray(weights, dtype=np.float32)
        if idf.ndim != 1 or not np.isfinite(idf).all() or (idf <= 0).any():
            raise ValueError("Invalid TF-IDF weights.")
        state = {"corpus": key, "tokens": tokens, "idf": idf.tolist()}
        if path and not path.is_file():
            write_json(path, state)
        self._vocab = {tok: idx for idx, tok in enumerate(tokens)}
        self._idf = idf
        self._corpus_key = key
        self._fingerprint = fingerprint(state, prefix="tfidf_", length=32)
        return self

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if self._idf is None:
            raise ValueError("Fit TF-IDF on eligible demonstrations before encoding.")
        mat = np.zeros((len(texts), len(self._vocab)), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            counts = Counter(_tokenize(text, include_bigrams=self.include_bigrams))
            for tok, cnt in counts.items():
                col = self._vocab.get(tok)
                if col is not None:
                    mat[row_idx, col] = (1.0 + math.log(cnt)) * float(self._idf[col])
        return _l2_normalize(mat)


class SentenceTransformerTextEncoder:
    """Load a sentence-transformers model on demand."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", *, device: str | None = None) -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    @property
    def name(self) -> str:
        return f"sentence_transformer:{self.model_name}"

    @property
    def fingerprint(self) -> str:
        return fingerprint({"encoder": "sentence_transformer", "model": self.model_name}, prefix="txt_", length=16)

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for SentenceTransformerTextEncoder. "
                    "Install with `pip install 'icltoolkit[text]'`."
                ) from exc
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        model = self._load()
        emb = model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(emb, dtype=np.float32)


class HFTextEncoder:
    """Mean-pool token embeddings from a Hugging Face model."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", *, device: str | None = None, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._tokenizer = None
        self._model = None

    @property
    def name(self) -> str:
        return f"hf_text:{self.model_name}"

    @property
    def fingerprint(self) -> str:
        return fingerprint({"encoder": "hf_text", "model": self.model_name}, prefix="txt_", length=16)

    def _load(self):
        if self._model is None:
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "torch and transformers are required for HFTextEncoder. "
                    "Install with `pip install 'icltoolkit[vision]'`."
                ) from exc
            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._device = dev
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name).to(dev)
            self._model.eval()
        return self._tokenizer, self._model

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        tokenizer, model = self._load()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                encoded = tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(self._device)
                outputs = model(**encoded)
                mask = encoded["attention_mask"].unsqueeze(-1).float()
                pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                chunks.append(pooled.cpu().numpy())
        mat = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)
        return _l2_normalize(mat)


class CLIPTextEncoder:
    """Encode text with a lazily loaded CLIP model."""

    def __init__(self, model_name: str = "openai/clip-vit-large-patch14", *, device: str | None = None, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._processor = None
        self._model = None

    @property
    def name(self) -> str:
        return f"clip_text:{self.model_name}"

    @property
    def fingerprint(self) -> str:
        return fingerprint({"encoder": "clip_text", "model": self.model_name}, prefix="txt_", length=16)

    def _load(self):
        if self._model is None:
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor
            except ImportError as exc:
                raise ImportError(
                    "torch and transformers are required for CLIPTextEncoder. "
                    "Install with `pip install 'icltoolkit[vision]'`."
                ) from exc
            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._device = dev
            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            self._model = CLIPModel.from_pretrained(self.model_name).to(dev)
            self._model.eval()
        return self._processor, self._model

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        import torch

        processor, model = self._load()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                inputs = processor(text=batch, padding=True, truncation=True, return_tensors="pt").to(self._device)
                feats = model.get_text_features(**inputs)
                chunks.append(feats.cpu().numpy())
        mat = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)
        return _l2_normalize(mat)


default_registry.register("text_encoder", "hash", HashTextEncoder)
default_registry.register("text_encoder", "hash_text", HashTextEncoder)
default_registry.register("text_encoder", "tfidf", TfidfTextEncoder)
default_registry.register("text_encoder", "tfidf_text", TfidfTextEncoder)
default_registry.register("text_encoder", "sentence_transformer", SentenceTransformerTextEncoder)
default_registry.register("text_encoder", "hf", HFTextEncoder)
default_registry.register("text_encoder", "clip", CLIPTextEncoder)
