"""Image embedding via OpenCLIP (inference only, pretrained weights)."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalizes a vector (d,) or a batch (n, d). Zero vectors stay zero."""
    v = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norms, eps)


class ImageEmbedder:
    """Wraps an OpenCLIP model; the vector dimension is discovered from the model output."""

    def __init__(self, model_name: str, pretrained: str | None = None, device: str = "cpu", batch_size: int = 16,
                 finetuned_weights: str | None = None):
        import open_clip
        import torch

        self._torch = torch
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size

        kwargs = {"pretrained": pretrained} if pretrained else {}
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, **kwargs)
        if finetuned_weights:
            ckpt = torch.load(finetuned_weights, map_location="cpu", weights_only=True)
            if ckpt.get("meta", {}).get("model") not in (None, model_name):
                raise ValueError(f"{finetuned_weights} was trained from {ckpt['meta']['model']}, not {model_name}")
            model.visual.load_state_dict(ckpt["visual"])
            logger.info("Loaded fine-tuned image encoder from %s (%s)", finetuned_weights, ckpt.get("meta"))
        self.model = model.to(device).eval()
        self.preprocess = preprocess
        self.dim = self._probe_dim()
        logger.info("Loaded embedder %s (dim=%d) on %s", model_name, self.dim, device)

    def _probe_dim(self) -> int:
        dummy = Image.new("RGB", (224, 224), (127, 127, 127))
        return int(self._encode([dummy]).shape[-1])

    def _encode(self, images: Sequence[Image.Image]) -> np.ndarray:
        torch = self._torch
        batch = torch.stack([self.preprocess(img.convert("RGB")) for img in images]).to(self.device)
        with torch.inference_mode():
            features = self.model.encode_image(batch)
        return features.float().cpu().numpy()

    def embed(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Returns L2-normalized embeddings, shape (n, dim)."""
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        chunks = [self._encode(images[i : i + self.batch_size]) for i in range(0, len(images), self.batch_size)]
        return l2_normalize(np.concatenate(chunks, axis=0))

    def embed_one(self, image: Image.Image) -> np.ndarray:
        return self.embed([image])[0]

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        """L2-normalized text embeddings (same space as images), shape (n, dim)."""
        import open_clip

        torch = self._torch
        if getattr(self, "_tokenizer", None) is None:
            self._tokenizer = open_clip.get_tokenizer(self.model_name)
        tokens = self._tokenizer(list(texts)).to(self.device)
        with torch.inference_mode():
            features = self.model.encode_text(tokens)
        return l2_normalize(features.float().cpu().numpy())
