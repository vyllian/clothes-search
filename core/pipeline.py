"""Image -> vector pipeline shared by catalog indexing and user queries.

Using exactly this code on both sides guarantees that catalog and query vectors
live in the same space (same detector settings, background fill, preprocessing).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from core.config import Settings
from core.detector import Box, ClothingDetector, Detection, extract_item, match_detection, select_detection
from core.embedder import ImageEmbedder
from core.timing import StageTimer

logger = logging.getLogger(__name__)


@dataclass
class DetectionInfo:
    found: bool
    boxes: list[list[float]] = field(default_factory=list)
    used_box: list[float] | None = None
    classes: list[str] = field(default_factory=list)
    used_class: str | None = None

    def as_dict(self) -> dict:
        return {
            "found": self.found,
            "boxes": self.boxes,
            "used_box": self.used_box,
            "classes": self.classes,
            "used_class": self.used_class,
        }


@dataclass
class PipelineResult:
    vector: np.ndarray
    detection: DetectionInfo
    timings: dict[str, float]


def _round_box(box: Box) -> list[float]:
    return [round(float(v), 1) for v in box]


class VisionPipeline:
    def __init__(self, embedder: ImageEmbedder, detector: ClothingDetector | None, settings: Settings):
        self.embedder = embedder
        self.detector = detector
        self.settings = settings

    @classmethod
    def from_settings(cls, settings: Settings) -> VisionPipeline:
        device = settings.resolve_device()
        detector = None
        if settings.detector.enabled:
            weights = settings.resolve_path(settings.detector.weights_path)
            if not weights.is_file():
                raise FileNotFoundError(
                    f"Detector weights not found: {weights}. Download them (see README) or set detector.enabled=false."
                )
            detector = ClothingDetector(str(weights), settings.detector, device)
        embedder = ImageEmbedder(
            settings.embedding.model_name,
            settings.embedding.pretrained,
            device,
            settings.embedding.batch_size,
        )
        return cls(embedder, detector, settings)

    @property
    def dim(self) -> int:
        return self.embedder.dim

    def prepare(
        self,
        image: Image.Image,
        box: Box | None = None,
        use_detector: bool = True,
        timer: StageTimer | None = None,
    ) -> tuple[Image.Image, DetectionInfo]:
        """Detection + item extraction. Returns the image to embed and detection info."""
        timer = timer or StageTimer()
        cfg = self.settings.detector

        detections: list[Detection] = []
        if use_detector and self.detector is not None:
            with timer.stage("detection"):
                detections = self.detector.detect(image)

        info = DetectionInfo(
            found=bool(detections),
            boxes=[_round_box(d.box) for d in detections],
            classes=[d.class_name for d in detections],
        )

        chosen: Detection | None
        if box is not None:
            # Client explicitly selected a region: prefer a matching detection (to reuse its mask).
            chosen = match_detection(detections, box)
            target_box, target_mask = (chosen.box, chosen.mask) if chosen else (box, None)
        else:
            chosen = select_detection(detections, cfg.selection_policy)
            target_box, target_mask = (chosen.box, chosen.mask) if chosen else (None, None)

        if target_box is None:
            # Nothing detected: fall back to the full image (request is not rejected).
            return image, info

        with timer.stage("extraction"):
            item = extract_item(
                image,
                target_box,
                target_mask,
                background_color=tuple(cfg.background_color),
                padding=cfg.crop_padding,
                pad_to_square=cfg.pad_to_square,
            )
        info.used_box = _round_box(target_box)
        info.used_class = chosen.class_name if chosen else None
        return item, info

    def process(self, image: Image.Image, box: Box | None = None, use_detector: bool = True) -> PipelineResult:
        timer = StageTimer()
        item, info = self.prepare(image, box=box, use_detector=use_detector, timer=timer)
        with timer.stage("embedding"):
            vector = self.embedder.embed_one(item)
        return PipelineResult(vector=vector, detection=info, timings=timer.as_dict())

    def process_batch(self, images: list[Image.Image], use_detector: bool = True) -> list[PipelineResult]:
        """Batch variant for indexing: detection per image, embedding in batches."""
        prepared, timers = [], []
        for img in images:
            timer = StageTimer()
            prepared.append(self.prepare(img, use_detector=use_detector, timer=timer))
            timers.append(timer)
        vectors = self.embedder.embed([item for item, _ in prepared])
        return [
            PipelineResult(vector=vec, detection=info, timings=t.as_dict())
            for vec, (_, info), t in zip(vectors, prepared, timers)
        ]
