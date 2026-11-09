"""Lightweight stand-ins for the detector and embedder (no model weights needed)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from core.detector import Detection
from core.embedder import l2_normalize


class ColorEmbedder:
    """Embeds an image as its normalized mean RGB color (+ constant), dim=4.

    Ignores pure-white pixels (the background fill), so a cut-out item embeds as its own color.
    """

    dim = 4

    def __init__(self):
        self.calls = 0

    def _vec(self, img: Image.Image) -> np.ndarray:
        arr = np.asarray(img.convert("RGB")).reshape(-1, 3).astype(np.float32)
        fg = arr[(arr < 250).any(axis=1)]
        mean = (fg if len(fg) else arr).mean(axis=0) / 255.0
        return np.array([*mean, 0.2], dtype=np.float32)

    def embed(self, images):
        self.calls += len(images)
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._vec(i) for i in images]))

    def embed_one(self, image):
        return self.embed([image])[0]


class HalvesDetector:
    """Detects a 'coat' in the upper half and 'trousers' in the lower half, plus an out-of-scope bag."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.calls = 0

    def detect(self, image: Image.Image) -> list[Detection]:
        self.calls += 1
        if not self.enabled:
            return []
        w, h = image.size

        def make(box, conf, name):
            x1, y1, x2, y2 = box
            mask = np.zeros((h, w), dtype=bool)
            mask[y1:y2, x1:x2] = True
            return Detection(box=(float(x1), float(y1), float(x2), float(y2)), confidence=conf, class_id=0, class_name=name, mask=mask)

        return [
            make((0, 0, w, h // 2), 0.9, "long_sleeved_outwear"),
            make((0, h // 2, w, h), 0.7, "trousers"),
            make((0, 0, w // 4, h // 4), 0.95, "bag, wallet"),
        ]


def two_tone(top: tuple[int, int, int], bottom: tuple[int, int, int], size=(60, 80)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, bottom)
    img.paste(top, (0, 0, w, h // 2))
    return img
