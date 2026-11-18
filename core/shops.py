"""Catalog of real shop products: H&M and Myntra (Fashion Product Images), merged into one catalog.

Sources (download / attach on Kaggle, see training/kaggle_shops.ipynb):
  H&M     Kaggle competition "h-and-m-personalized-fashion-recommendations" (non-commercial and
          academic use): articles.csv + images/<first 3 digits>/<article_id>.jpg
  Myntra  Kaggle dataset "paramaggarwal/fashion-product-images-dataset": styles.csv,
          styles/<id>.json (brand, price, link, when present) + images/<id>.jpg

Every H&M article (one colour of a model) and every Myntra style is one product with one image.
Only garments in the system scope are kept (category normalized as everywhere else). Metadata
comes from the shops themselves - title, description, brand, colour, gender, price, link - so no
synthetic brand/price is added (index with --no-synthetic). Colour is mapped from the shop's
colour name to the basic vocabulary used by the filters; H&M has no real prices (the competition
prices are scaled), so `price` is set for Myntra products only, in INR (`currency`).

Output (the usual catalog layout, data dir = CS_CATALOG__DATA_DIR, e.g. data/shops):
  catalog/products.jsonl, catalog/images/<product_id>.jpg (resized), manifest.json
"""

from __future__ import annotations

import csv
import html
import json
import logging
import random
import re
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from core.catalog import COLOR_NAMES
from core.categories import normalize_category
from core.config import Settings, get_settings

logger = logging.getLogger(__name__)

HM_GROUPS = {"Garment Upper body", "Garment Lower body", "Garment Full body"}
HM_GENDER = {"Ladieswear": "women", "Divided": "women", "Menswear": "men", "Baby/Children": "kids", "Sport": "unisex"}
MYNTRA_GENDER = {"Men": "men", "Women": "women", "Boys": "kids", "Girls": "kids", "Unisex": "unisex"}
MYNTRA_SUBCATEGORIES = {"Topwear", "Bottomwear", "Dress", "Apparel Set", "Loungewear and Nightwear"}

# Colour words -> basic colour. The *last* colour word of a name wins ("Yellowish Brown" -> brown,
# "Navy Blue" -> blue, "Greyish Beige" -> beige).
_COLOR_WORDS = {
    "black": "black", "white": "white", "off": None, "cream": "white", "ivory": "white",
    "grey": "gray", "gray": "gray", "charcoal": "gray", "silver": "gray", "metal": "gray", "steel": "gray",
    "beige": "beige", "khaki": "beige", "nude": "beige", "skin": "beige", "taupe": "beige", "camel": "beige",
    "brown": "brown", "mole": "brown", "coffee": "brown", "tan": "brown", "bronze": "brown", "rust": "brown",
    "mushroom": "brown", "chocolate": "brown",
    "red": "red", "maroon": "red", "burgundy": "red", "wine": "red", "rose": "pink",
    "orange": "orange", "coral": "orange", "peach": "orange",
    "yellow": "yellow", "mustard": "yellow", "gold": "yellow", "lemon": "yellow",
    "green": "green", "olive": "green", "lime": "green", "mint": "green", "teal": "green", "sea": None,
    "blue": "blue", "navy": "blue", "turquoise": "blue", "denim": "blue", "indigo": "blue", "aqua": "blue",
    "purple": "purple", "lilac": "purple", "lavender": "purple", "violet": "purple", "mauve": "purple",
    "magenta": "pink", "pink": "pink", "fuchsia": "pink",
}


def color_from_name(name: str | None) -> str | None:
    """Shop colour name -> one of core.catalog.COLOR_NAMES, None if unknown / multi-coloured."""
    if not name:
        return None
    found = None
    for word in re.findall(r"[a-z]+", name.lower()):
        w = word[:-3] if word.endswith("ish") else word  # bluish, greyish, yellowish
        w = {"blu": "blue", "grey": "grey", "yellow": "yellow", "green": "green", "redd": "red", "pink": "pink"}.get(w, w)
        if _COLOR_WORDS.get(w):
            found = _COLOR_WORDS[w]
    return found if found in COLOR_NAMES else None


def find_source(root: Path, marker: str) -> Path | None:
    """Directory under `root` that contains `marker` (Kaggle mounts inputs at varying depths)."""
    hits = sorted(root.rglob(marker), key=lambda p: len(p.parts))
    return hits[0].parent if hits else None


def _clean_text(text: str | None, limit: int = 600) -> str | None:
    if not text:
        return None
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(text)))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit] or None


def _in_scope(category: str, settings: Settings) -> bool:
    return category != "other" and category not in {c.lower() for c in settings.catalog.excluded_categories} \
        and category not in {"shoes", "sock", "hat", "scarf", "tights"}


def iter_hm(src: Path, settings: Settings) -> Iterator[dict]:
    """H&M articles in scope -> raw product records (image path not yet copied)."""
    with (src / "articles.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("product_group_name") not in HM_GROUPS:
                continue
            category = normalize_category(row.get("product_type_name"))
            if not _in_scope(category, settings):
                continue
            aid = row["article_id"].zfill(10)
            image = src / "images" / aid[:3] / f"{aid}.jpg"
            if not image.is_file():
                continue
            colour_name = row.get("colour_group_name")
            yield {
                "product_id": f"hm-{aid}",
                "source_image": image,
                "metadata": {
                    "title": (row.get("prod_name") or "").strip() or None,
                    "description": _clean_text(row.get("detail_desc")),
                    "category": category,
                    "category_raw": row.get("product_type_name"),
                    "brand": "H&M",
                    "color": color_from_name(row.get("perceived_colour_master_name")) or color_from_name(colour_name),
                    "color_name": colour_name,
                    "gender": HM_GENDER.get(row.get("index_group_name") or ""),
                    "department": row.get("department_name"),
                    "url": f"https://www2.hm.com/en_gb/productpage.{aid}.html",
                    "source_dataset": "hm",
                },
            }


def _read_myntra_styles(path: Path) -> Iterator[dict]:
    """styles.csv has unquoted commas in the last column (product name): split the first 9 only."""
    with path.open(encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        for line in f:
            parts = line.rstrip("\n").split(",", len(header) - 1)
            if len(parts) == len(header):
                yield dict(zip(header, parts))


def _myntra_details(src: Path, sid: str) -> dict:
    """Optional per-style JSON of the full dataset: brand, price, link, description."""
    path = src / "styles" / f"{sid}.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8")).get("data") or {}
    except (OSError, ValueError):
        return {}
    desc = ((data.get("productDescriptors") or {}).get("description") or {}).get("value")
    price = data.get("discountedPrice") or data.get("price")
    url = data.get("landingPageUrl")
    return {
        "brand": data.get("brandName"),
        "price": float(price) if isinstance(price, (int, float)) and price > 0 else None,
        "price_original": float(data["price"]) if isinstance(data.get("price"), (int, float)) and data["price"] > 0 else None,
        "url": f"https://www.myntra.com/{url.lstrip('/')}" if url else None,
        "description": _clean_text(desc),
    }


def iter_myntra(src: Path, settings: Settings) -> Iterator[dict]:
    for row in _read_myntra_styles(src / "styles.csv"):
        if row.get("masterCategory") != "Apparel" or row.get("subCategory") not in MYNTRA_SUBCATEGORIES:
            continue
        category = normalize_category(row.get("articleType"))
        if not _in_scope(category, settings):
            continue
        sid = row["id"].strip()
        image = src / "images" / f"{sid}.jpg"
        if not image.is_file():
            continue
        details = _myntra_details(src, sid)
        title = (row.get("productDisplayName") or "").strip() or None
        meta = {
            "title": title,
            "description": details.get("description"),
            "category": category,
            "category_raw": row.get("articleType"),
            "brand": details.get("brand") or (title.split()[0] if title else None),
            "color": color_from_name(row.get("baseColour")),
            "color_name": row.get("baseColour"),
            "gender": MYNTRA_GENDER.get(row.get("gender") or ""),
            "season": row.get("season") or None,
            "usage": row.get("usage") or None,
            "price": details.get("price"),
            "price_original": details.get("price_original"),
            "currency": "INR" if details.get("price") else None,
            "url": details.get("url"),
            "source_dataset": "myntra",
        }
        if not details.get("brand"):
            meta["brand_source"] = "title"  # first word of the product name, not a brand field
        yield {"product_id": f"myn-{sid}", "source_image": image, "metadata": meta}


def _resize_copy(src: Path, dest: Path, max_side: int) -> bool:
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            im.save(dest, format="JPEG", quality=85, optimize=True)
        return True
    except (OSError, ValueError) as e:
        logger.warning("Skipping %s: %s", src, e)
        return False


def prepare(
    hm_dir: Path | None,
    myntra_dir: Path | None,
    max_per_source: int | None = None,
    max_side: int = 512,
    workers: int = 8,
    settings: Settings | None = None,
) -> dict:
    """Builds the merged shop catalog in the data dir; returns the manifest."""
    from core.lookbench import data_dir, products_file

    settings = settings or get_settings()
    root = data_dir(settings)
    images_dir = root / "catalog" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(settings.catalog.seed)

    records, sources = [], {}
    for name, src, it in (("hm", hm_dir, iter_hm), ("myntra", myntra_dir, iter_myntra)):
        if src is None:
            continue
        found = list(it(Path(src), settings))
        if max_per_source and len(found) > max_per_source:
            found = sorted(rng.sample(found, max_per_source), key=lambda r: r["product_id"])
        sources[name] = {"path": str(src), "products": len(found)}
        logger.info("%s: %d products in scope", name, len(found))
        records += found
    if not records:
        raise FileNotFoundError("No shop source found (H&M articles.csv / Myntra styles.csv)")

    def copy(rec: dict) -> dict | None:
        ref = f"catalog/images/{rec['product_id']}.jpg"
        dest = root / ref
        if not dest.is_file() and not _resize_copy(rec["source_image"], dest, max_side):
            return None
        meta = {k: v for k, v in rec["metadata"].items() if v not in (None, "")}
        meta["image_url"] = ref
        return {"product_id": rec["product_id"], "images": [ref], "metadata": meta}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        products = [p for p in pool.map(copy, records) if p]

    with products_file(settings).open("w", encoding="utf-8") as f:
        for p in products:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    manifest = {
        "dataset": "shops (H&M + Myntra)",
        "seed": settings.catalog.seed,
        "sources": sources,
        "products": len(products),
        "images": len(products),
        "max_side": max_side,
        "categories": dict(Counter(p["metadata"]["category"] for p in products).most_common()),
        "by_source": dict(Counter(p["metadata"]["source_dataset"] for p in products)),
        "with_price": sum("price" in p["metadata"] for p in products),
        "with_color": sum("color" in p["metadata"] for p in products),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Shop catalog: %d products -> %s", len(products), products_file(settings))
    return manifest
