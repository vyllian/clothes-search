"""Clothing detection/segmentation (YOLOv8-seg) and item extraction with background removal."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from core.categories import category_group, normalize_category
from core.config import PROJECT_ROOT, DetectorSettings

# Keep Ultralytics settings inside the project instead of the user profile.
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".cache" / "ultralytics"))

logger = logging.getLogger(__name__)

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in original image pixels


@dataclass
class Detection:
    box: Box
    confidence: float
    class_id: int
    class_name: str
    mask: np.ndarray | None = field(default=None, repr=False)  # bool HxW, original resolution

    @property
    def category(self) -> str:
        """Detector class mapped to the canonical catalog vocabulary."""
        return normalize_category(self.class_name)

    @property
    def area(self) -> float:
        if self.mask is not None:
            return float(self.mask.sum())
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class ClothingDetector:
    """Thin wrapper over Ultralytics YOLOv8-seg returning masks at original resolution."""

    def __init__(self, weights_path: str, settings: DetectorSettings, device: str = "cpu"):
        from ultralytics import YOLO

        self.settings = settings
        self.device = device
        self.model = YOLO(weights_path)
        if getattr(self.model, "task", None) != "segment":
            raise ValueError(f"Detector weights must be a segmentation model, got task={self.model.task!r}")
        self.class_names: dict[int, str] = dict(self.model.names)
        logger.info("Loaded detector %s (%d classes) on %s", weights_path, len(self.class_names), device)

    def detect(self, image: Image.Image) -> list[Detection]:
        result = self.model.predict(
            source=image,
            conf=self.settings.conf_threshold,
            iou=self.settings.iou_threshold,
            imgsz=self.settings.image_size,
            device=self.device,
            retina_masks=True,  # masks in original image resolution
            verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        masks = result.masks.data.cpu().numpy() > 0.5 if result.masks is not None else [None] * len(boxes)

        detections = [
            Detection(
                box=tuple(float(v) for v in box),
                confidence=float(conf),
                class_id=int(cls),
                class_name=self.class_names.get(int(cls), str(cls)),
                mask=mask,
            )
            for box, conf, cls, mask in zip(boxes, confs, classes, masks)
        ]
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


def select_detection(detections: list[Detection], policy: str, category_hint: str | None = None) -> Detection | None:
    """Chooses the item to embed when several are detected.

    With a category hint (known product category in the catalog, or a category filter in a query)
    only compatible detections are considered: same canonical category first, then the same body
    zone (e.g. "long_sleeved_outwear" for a coat). Returns None if nothing is compatible.
    """
    candidates = detections
    if category_hint:
        hint = normalize_category(category_hint)
        exact = [d for d in detections if d.category == hint]
        group = category_group(hint)
        candidates = exact or ([d for d in detections if group and category_group(d.category) == group])
    if not candidates:
        return None
    if policy == "largest_area":
        return max(candidates, key=lambda d: d.area)
    return max(candidates, key=lambda d: d.confidence)


def match_detection(detections: list[Detection], box: Box) -> Detection | None:
    """Finds the detection that best overlaps a client-selected box (IoU), if any."""
    best, best_iou = None, 0.0
    for d in detections:
        iou = box_iou(d.box, box)
        if iou > best_iou:
            best, best_iou = d, iou
    return best if best_iou >= 0.5 else None


def box_iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def clip_box(box: Box, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return (
        int(max(0, min(width - 1, np.floor(x1)))),
        int(max(0, min(height - 1, np.floor(y1)))),
        int(max(1, min(width, np.ceil(x2)))),
        int(max(1, min(height, np.ceil(y2)))),
    )


def extract_item(
    image: Image.Image,
    box: Box,
    mask: np.ndarray | None,
    background_color: tuple[int, int, int] = (255, 255, 255),
    padding: float = 0.05,
    pad_to_square: bool = True,
) -> Image.Image:
    """Crops the item by its box and replaces pixels outside the mask with a flat background.

    Without a mask (e.g. a client-provided box that matches no detection) only the crop is applied.
    """
    arr = np.asarray(image.convert("RGB"))
    h, w = arr.shape[:2]

    x1, y1, x2, y2 = box
    pad_x, pad_y = (x2 - x1) * padding, (y2 - y1) * padding
    cx1, cy1, cx2, cy2 = clip_box((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), w, h)
    if cx2 <= cx1 or cy2 <= cy1:
        raise ValueError(f"Degenerate box after clipping: {box}")

    crop = arr[cy1:cy2, cx1:cx2].copy()
    if mask is not None:
        if mask.shape != (h, w):
            raise ValueError(f"Mask shape {mask.shape} does not match image {(h, w)}")
        m = mask[cy1:cy2, cx1:cx2]
        if m.any():
            crop[~m] = np.array(background_color, dtype=np.uint8)
        else:
            logger.warning("Empty mask inside box %s; using plain crop", box)

    out = Image.fromarray(crop)
    if pad_to_square:
        out = pad_square(out, background_color)
    return out


def pad_square(image: Image.Image, color: tuple[int, int, int]) -> Image.Image:
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), tuple(color))
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas
