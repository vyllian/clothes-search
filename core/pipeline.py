"""Image -> vector pipeline shared by catalog indexing and user queries.

Using exactly this code on both sides guarantees that catalog and query vectors
live in the same space (same detector settings, background fill, preprocessing).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from core.categories import ZERO_SHOT_LABELS, category_prompt, normalize_category
from core.config import Settings
from core.detector import Box, ClothingDetector, Detection, extract_item, match_detection, select_detection
from core.embedder import ImageEmbedder, l2_normalize
from core.timing import StageTimer

logger = logging.getLogger(__name__)


@dataclass
class DetectionInfo:
    found: bool
    boxes: list[list[float]] = field(default_factory=list)
    used_box: list[float] | None = None
    classes: list[str] = field(default_factory=list)
    used_class: str | None = None
    # None: no hint given; False: hint given but no compatible item was detected (full image used).
    category_hint_matched: bool | None = None

    def as_dict(self) -> dict:
        return {
            "found": self.found,
            "boxes": self.boxes,
            "used_box": self.used_box,
            "classes": self.classes,
            "used_class": self.used_class,
            "category_hint_matched": self.category_hint_matched,
        }


@dataclass
class PipelineResult:
    vector: np.ndarray
    detection: DetectionInfo
    timings: dict[str, float]
    item: Image.Image | None = field(default=None, repr=False)  # the image actually embedded


def _round_box(box: Box) -> list[float]:
    return [round(float(v), 1) for v in box]


class VisionPipeline:
    def __init__(self, embedder: ImageEmbedder, detector: ClothingDetector | None, settings: Settings):
        self.embedder = embedder
        self.detector = detector
        self.settings = settings
        self._label_vectors: np.ndarray | None = None
        self._text_vectors: dict[str, np.ndarray] = {}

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
            finetuned_weights=str(settings.resolve_path(settings.embedding.finetuned_weights))
            if settings.embedding.finetuned_weights else None,
        )
        return cls(embedder, detector, settings)

    @property
    def dim(self) -> int:
        return self.embedder.dim

    @property
    def supports_text(self) -> bool:
        return hasattr(self.embedder, "embed_text")

    def classify(self, vectors: np.ndarray) -> list[str | None]:
        """Zero-shot category of each image vector (nearest category prompt); None without a text encoder."""
        vectors = np.atleast_2d(vectors)
        if not self.supports_text:
            return [None] * len(vectors)
        if self._label_vectors is None:
            self._label_vectors = self.embedder.embed_text([category_prompt(c) for c in ZERO_SHOT_LABELS])
        best = np.argmax(vectors @ self._label_vectors.T, axis=1)
        return [ZERO_SHOT_LABELS[i] for i in best]

    def text_vector(self, category: str) -> np.ndarray:
        if category not in self._text_vectors:
            self._text_vectors[category] = self.embedder.embed_text([category_prompt(category)])[0]
        return self._text_vectors[category]

    def query_vector(self, vector: np.ndarray, used_class: str | None) -> tuple[np.ndarray, str | None]:
        """Final query vector and query category (for category boost), per `retrieval` settings.

        Applied to user queries only; catalog vectors are pure image embeddings.
        """
        cfg = self.settings.retrieval
        category = None
        if cfg.query_category_source == "zero_shot":
            category = self.classify(vector)[0]
        elif cfg.query_category_source == "detector" and used_class:
            category = normalize_category(used_class)
        if category == "other":
            category = None
        if category and cfg.text_fusion_weight > 0 and self.supports_text:
            vector = l2_normalize(vector + cfg.text_fusion_weight * self.text_vector(category))
        return vector, category

    def detect(self, image: Image.Image, timer: StageTimer | None = None) -> list[Detection]:
        """Runs the detector only (step 1 of the two-step flow). Empty list if the detector is disabled.

        Items outside the system scope (bags, glasses, belts, ... – `catalog.excluded_categories`)
        are dropped, so they are never offered to the user nor embedded instead of a garment.
        """
        if self.detector is None:
            return []
        timer = timer or StageTimer()
        with timer.stage("detection"):
            detections = self.detector.detect(image)
        excluded = {c.lower() for c in self.settings.catalog.excluded_categories}
        return [d for d in detections if d.category not in excluded]

    def extract(self, image: Image.Image, detection: Detection) -> Image.Image:
        """Cut-out of one detected item, exactly as it would be embedded."""
        cfg = self.settings.detector
        return extract_item(
            image,
            detection.box,
            detection.mask,
            background_color=tuple(cfg.background_color),
            padding=cfg.crop_padding,
            pad_to_square=cfg.pad_to_square,
        )

    def prepare(
        self,
        image: Image.Image,
        box: Box | None = None,
        use_detector: bool = True,
        timer: StageTimer | None = None,
        category_hint: str | None = None,
        detections: list[Detection] | None = None,
        item_index: int | None = None,
        full_image: bool = False,
    ) -> tuple[Image.Image, DetectionInfo]:
        """Detection + item extraction. Returns the image to embed and detection info.

        Item choice, in priority order:
          `full_image` (user chose "whole photo") > `item_index` (user picked a detected item)
          > explicit `box` > detection compatible with `category_hint` > selection policy.
        `detections` may be passed in (cached from step 1) to skip running the detector again.
        If a hint is given but no compatible item is found, the full image is used rather than
        a wrong item (e.g. trousers on a blouse product photo).
        """
        timer = timer or StageTimer()
        cfg = self.settings.detector

        if detections is None:
            detections = self.detect(image, timer) if use_detector else []

        info = DetectionInfo(
            found=bool(detections),
            boxes=[_round_box(d.box) for d in detections],
            classes=[d.class_name for d in detections],
        )

        chosen: Detection | None
        if full_image:
            return image, info
        if item_index is not None:
            if not 0 <= item_index < len(detections):
                raise IndexError(f"item_index {item_index} out of range (0..{len(detections) - 1})")
            chosen = detections[item_index]
            target_box, target_mask = chosen.box, chosen.mask
        elif box is not None:
            # Client explicitly selected a region: prefer a matching detection (to reuse its mask).
            chosen = match_detection(detections, box)
            target_box, target_mask = (chosen.box, chosen.mask) if chosen else (box, None)
        else:
            chosen = select_detection(detections, cfg.selection_policy, category_hint)
            target_box, target_mask = (chosen.box, chosen.mask) if chosen else (None, None)
            if category_hint and detections:
                info.category_hint_matched = chosen is not None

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

    def process(
        self,
        image: Image.Image,
        box: Box | None = None,
        use_detector: bool = True,
        category_hint: str | None = None,
        detections: list[Detection] | None = None,
        item_index: int | None = None,
        full_image: bool = False,
    ) -> PipelineResult:
        timer = StageTimer()
        item, info = self.prepare(
            image,
            box=box,
            use_detector=use_detector,
            timer=timer,
            category_hint=category_hint,
            detections=detections,
            item_index=item_index,
            full_image=full_image,
        )
        with timer.stage("embedding"):
            vector = self.embedder.embed_one(item)
        return PipelineResult(vector=vector, detection=info, timings=timer.as_dict(), item=item)

    def process_batch(
        self,
        images: list[Image.Image],
        use_detector: bool = True,
        category_hints: list[str | None] | None = None,
    ) -> list[PipelineResult]:
        """Batch variant for indexing: detection per image, embedding in batches."""
        hints = category_hints or [None] * len(images)
        prepared, timers = [], []
        for img, hint in zip(images, hints):
            timer = StageTimer()
            prepared.append(self.prepare(img, use_detector=use_detector, timer=timer, category_hint=hint))
            timers.append(timer)
        vectors = self.embedder.embed([item for item, _ in prepared])
        return [
            PipelineResult(vector=vec, detection=info, timings=t.as_dict(), item=item)
            for vec, (item, info), t in zip(vectors, prepared, timers)
        ]
