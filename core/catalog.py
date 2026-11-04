"""Product metadata: normalization of dataset annotations, color estimation, synthetic fields.

Rules for metadata (requirements, section 8/12):
- values present in the source dataset are mapped as-is (normalized vocabulary);
- color is not annotated in LookBench, so it is *estimated* from item pixels and marked `color_source: "estimated"`;
- brand and price do not exist in the datasets; they are generated deterministically and marked
  `synthetic: true` with the list of generated fields in `synthetic_fields`.
"""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image

from core.categories import normalize_category  # noqa: F401  (re-exported for import scripts)

MATERIALS = {
    "leather", "suede", "denim", "cotton", "wool", "silk", "cashmere", "satin", "chiffon", "knit",
    "fleece", "lace", "sequin", "felt", "jersey", "rubber", "linen", "velvet", "corduroy", "nylon",
}
STYLES = {"casual", "formal", "elegant", "sporty", "business", "street", "retro", "feminine", "modern", "cozy"}


def split_attributes(*fields: str | None) -> list[str]:
    tokens: list[str] = []
    for f in fields:
        if not f:
            continue
        for part in f.split(","):
            p = part.strip().lower().replace("_", " ")
            if p and p not in {"false", "true", "none", "not applicable"} and p not in tokens:
                tokens.append(p)
    return tokens


def pick_vocab(attributes: list[str], vocab: set[str]) -> str | None:
    for a in attributes:
        if a in vocab:
            return a
    return None


# --- Color estimation -------------------------------------------------------------------------

COLOR_NAMES = ("black", "white", "gray", "beige", "brown", "red", "orange", "yellow", "green", "blue", "purple", "pink")


def _pixel_color_names(hsv: np.ndarray) -> np.ndarray:
    """Vectorized mapping of HSV pixels (H, S, V in 0..255) to basic color names (indices into COLOR_NAMES)."""
    h = hsv[:, 0].astype(np.float32) * (360.0 / 255.0)
    s = hsv[:, 1].astype(np.float32) / 255.0
    v = hsv[:, 2].astype(np.float32) / 255.0

    out = np.full(len(hsv), COLOR_NAMES.index("gray"), dtype=np.int64)

    def hue(lo, hi):
        return (h >= lo) & (h < hi)

    chromatic = s >= 0.2
    out[chromatic & (hue(0, 15) | hue(345, 361))] = COLOR_NAMES.index("red")
    out[chromatic & hue(15, 45)] = COLOR_NAMES.index("orange")
    out[chromatic & hue(45, 70)] = COLOR_NAMES.index("yellow")
    out[chromatic & hue(70, 170)] = COLOR_NAMES.index("green")
    out[chromatic & hue(170, 255)] = COLOR_NAMES.index("blue")
    out[chromatic & hue(255, 290)] = COLOR_NAMES.index("purple")
    out[chromatic & hue(290, 345)] = COLOR_NAMES.index("pink")
    # dark/desaturated orange-red tones read as brown, light desaturated warm tones as beige
    warm = hue(0, 50) | hue(345, 361)
    out[warm & chromatic & (v < 0.55)] = COLOR_NAMES.index("brown")
    out[warm & (s >= 0.1) & (s < 0.35) & (v >= 0.6)] = COLOR_NAMES.index("beige")
    out[(s < 0.12) & (v >= 0.85)] = COLOR_NAMES.index("white")
    out[v < 0.18] = COLOR_NAMES.index("black")
    return out


def estimate_color(
    item: Image.Image,
    background_color: tuple[int, int, int] | None = (255, 255, 255),
    max_side: int = 96,
    bg_tolerance: int = 6,
) -> str | None:
    """Dominant basic color of an extracted item; pixels equal to the fill background are ignored."""
    img = item.convert("RGB")
    img.thumbnail((max_side, max_side))
    rgb = np.asarray(img).reshape(-1, 3)
    if background_color is not None:
        diff = np.abs(rgb.astype(np.int16) - np.array(background_color, dtype=np.int16)).max(axis=1)
        keep = diff > bg_tolerance
        if keep.sum() >= 0.05 * len(rgb):
            rgb = rgb[keep]
    if len(rgb) == 0:
        return None
    hsv = np.asarray(Image.fromarray(rgb.reshape(-1, 1, 3)).convert("HSV")).reshape(-1, 3)
    counts = np.bincount(_pixel_color_names(hsv), minlength=len(COLOR_NAMES))
    return COLOR_NAMES[int(counts.argmax())]


# --- Synthetic fields -------------------------------------------------------------------------

SYNTHETIC_BRANDS = (
    "Aurelia", "Borealis", "Cobalt & Co", "Driftwood", "Ember Lane", "Fjordline",
    "Granite", "Halcyon", "Ivory Path", "Juniper", "Kestrel", "Lumen",
)

# Median synthetic price per category (arbitrary units), used only for filter demos.
_BASE_PRICE = {
    "coat": 160, "jacket": 120, "dress": 90, "shoes": 95, "jumpsuit": 80, "cape": 85, "sweater": 60,
    "cardigan": 60, "pants": 55, "skirt": 50, "blouse": 45, "shirt": 45, "sweatshirt": 45, "vest": 45,
    "shorts": 35, "t-shirt": 25, "hat": 30, "scarf": 30, "tights": 12, "sock": 8,
}


def _seeded_rng(product_id: str, seed: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{product_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def synthetic_fields(product_id: str, category: str | None, seed: int) -> dict:
    """Deterministic (per product id + seed) fake brand and price; re-running import gives the same values."""
    rng = _seeded_rng(product_id, seed)
    base = _BASE_PRICE.get(category or "", 50)
    price = round(float(base * rng.lognormal(mean=0.0, sigma=0.45)), 2)
    return {
        "brand": SYNTHETIC_BRANDS[int(rng.integers(len(SYNTHETIC_BRANDS)))],
        "price": max(price, 1.0),
        "synthetic": True,
        "synthetic_fields": ["brand", "price"],
    }
