"""LookBench dataset adapter (https://huggingface.co/datasets/srpone/look-bench).

- catalog products: studio product photos of the `real_streetlook` gallery (several images per
  product) + unlabeled distractor products from the `noise` subset;
- test queries: full street photos with a known target product (item_ID) and its bounding box.

Used by `scripts/import_catalog.py` and by the admin endpoint `POST /catalog/import`.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import time
from pathlib import Path

import numpy as np
from PIL import Image

from core.catalog import MATERIALS, STYLES, normalize_category, pick_vocab, split_attributes
from core.config import Settings, get_settings
from core.ingest import ProductSpec

logger = logging.getLogger(__name__)

HF_REPO = "srpone/look-bench"
HF_REVISION = "151449aa3a906899f29fd3e0a81a21e83a48c569"  # pinned for reproducibility
SUBSET = "real_streetlook"
FILES = [
    f"v20251201/{SUBSET}/query.parquet",
    f"v20251201/{SUBSET}/gallery.parquet",
    "v20251201/noise/noise_00000.parquet",
    "v20251201/version_info.json",
]


def data_dir(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    return settings.resolve_path(settings.catalog.data_dir)


def raw_dir(settings: Settings | None = None) -> Path:
    return data_dir(settings) / "lookbench"


def products_file(settings: Settings | None = None) -> Path:
    return data_dir(settings) / "catalog" / "products.jsonl"


def queries_file(settings: Settings | None = None) -> Path:
    return data_dir(settings) / "queries" / "queries.jsonl"


def is_downloaded(settings: Settings | None = None) -> bool:
    return all((raw_dir(settings) / f).is_file() for f in FILES)


def is_prepared(settings: Settings | None = None) -> bool:
    return products_file(settings).is_file() and queries_file(settings).is_file()


def download(settings: Settings | None = None) -> None:
    from huggingface_hub import hf_hub_download

    for f in FILES:
        path = hf_hub_download(HF_REPO, f, repo_type="dataset", revision=HF_REVISION, local_dir=raw_dir(settings))
        logger.info("Downloaded %s", path)


def _save_image(data: bytes, dest_no_ext: Path) -> Path:
    """Keeps original JPEG/PNG bytes; converts anything else (e.g. WEBP) to JPEG."""
    img = Image.open(io.BytesIO(data))
    if img.format in ("JPEG", "PNG"):
        dest = dest_no_ext.with_suffix(".jpg" if img.format == "JPEG" else ".png")
        dest.write_bytes(data)
    else:
        dest = dest_no_ext.with_suffix(".jpg")
        img.convert("RGB").save(dest, format="JPEG", quality=95)
    return dest


def _parse_bbox(text: str) -> list[float] | None:
    try:
        box = json.loads(text)
        return [float(v) for v in box] if len(box) == 4 else None
    except (ValueError, TypeError):
        return None


def prepare(noise_limit: int | None = None, settings: Settings | None = None) -> dict:
    """Builds data/catalog/products.jsonl, data/queries/queries.jsonl and data/manifest.json."""
    import pandas as pd

    settings = settings or get_settings()
    seed = settings.catalog.seed
    excluded = {c.lower() for c in settings.catalog.excluded_categories}
    root = data_dir(settings)
    base = raw_dir(settings) / "v20251201"

    def rel(path: Path) -> str:
        return path.relative_to(root).as_posix()

    cat_dir, q_dir = root / "catalog", root / "queries"
    (cat_dir / "images").mkdir(parents=True, exist_ok=True)
    (q_dir / "images").mkdir(parents=True, exist_ok=True)

    # Catalog: gallery items (studio photos), several images per product.
    gallery = pd.read_parquet(base / SUBSET / "gallery.parquet")
    products, excluded_products = [], set()
    for item_id, rows in gallery.groupby("item_ID", sort=False):
        first = rows.iloc[0]
        category = normalize_category(first["category"])
        product_id = f"lb-rsl-{item_id}"
        if category in excluded:
            excluded_products.add(product_id)
            continue
        images = [
            rel(_save_image(row["raw_image"]["bytes"], cat_dir / "images" / f"{product_id}_{k}"))
            for k, (_, row) in enumerate(rows.iterrows())
        ]
        attributes = split_attributes(first["main_attribute"], first["other_attributes"])
        products.append({
            "product_id": product_id,
            "images": images,
            "metadata": {
                "category": category,
                "category_raw": first["category"],
                "attributes": attributes,
                "material": pick_vocab(attributes, MATERIALS),
                "style": pick_vocab(attributes, STYLES),
                "source_dataset": f"lookbench/{SUBSET}",
                "image_url": images[0],
            },
        })
    n_gallery = len(products)

    # Distractors: unlabeled product photos from the noise subset (no category annotation).
    noise = pd.read_parquet(base / "noise" / "noise_00000.parquet")
    if noise_limit is not None and noise_limit < len(noise):
        noise = noise.sample(n=noise_limit, random_state=seed).sort_index()
    for _, row in noise.iterrows():
        product_id = f"lb-noise-{row['item_ID']}"
        img = rel(_save_image(row["image"]["bytes"], cat_dir / "images" / product_id))
        products.append({
            "product_id": product_id,
            "images": [img],
            "metadata": {"source_dataset": "lookbench/noise", "image_url": img},
        })

    with products_file(settings).open("w", encoding="utf-8") as f:
        for p in products:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # Queries: full street photos; the target product is identified by item_ID (+ annotated bbox).
    query = pd.read_parquet(base / SUBSET / "query.parquet")
    queries, raw_saved = [], {}
    for _, row in query.iterrows():
        target = f"lb-rsl-{row['item_ID']}"
        if target in excluded_products or normalize_category(row["category"]) in excluded:
            continue
        raw_bytes = row["raw_image"]["bytes"]
        key = hashlib.sha1(raw_bytes).hexdigest()
        if key not in raw_saved:  # several queries share the same outfit photo
            raw_saved[key] = rel(_save_image(raw_bytes, q_dir / "images" / f"photo_{len(raw_saved):04d}"))
        crop = rel(_save_image(row["image"]["bytes"], q_dir / "images" / f"crop_{row['item_ID']}"))
        queries.append({
            "query_id": f"lbq-{row['item_ID']}",
            "target_product_id": target,
            "image": raw_saved[key],
            "crop": crop,
            "bbox": _parse_bbox(row["bbox"]),
            "category": normalize_category(row["category"]),
            "category_raw": row["category"],
        })

    # Fixed split: 100 queries for the latency benchmark; evaluation uses all queries.
    rng = np.random.default_rng(seed)
    bench_idx = set(rng.choice(len(queries), size=min(100, len(queries)), replace=False).tolist())
    for i, q in enumerate(queries):
        q["benchmark"] = i in bench_idx
    with queries_file(settings).open("w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    manifest = {
        "source": {"repo": HF_REPO, "revision": HF_REVISION, "subset": SUBSET},
        "seed": seed,
        "excluded_categories": sorted(excluded),
        "catalog_products": len(products),
        "catalog_products_labeled": n_gallery,
        "catalog_products_noise": len(products) - n_gallery,
        "catalog_images": sum(len(p["images"]) for p in products),
        "excluded_gallery_products": len(excluded_products),
        "queries": len(queries),
        "queries_excluded": len(query) - len(queries),
        "query_photos": len(raw_saved),
        "benchmark_queries": len(bench_idx),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Prepared: %s", json.dumps(manifest))
    return manifest


def load_products(limit: int | None = None, settings: Settings | None = None) -> list[ProductSpec]:
    products = []
    with products_file(settings).open(encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            products.append(ProductSpec(p["product_id"], p["images"], p["metadata"]))
            if limit and len(products) >= limit:
                break
    return products


def load_queries(settings: Settings | None = None) -> list[dict]:
    with queries_file(settings).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def image_loader(settings: Settings | None = None):
    """Loads catalog/query images the same way the API prepares uploads (RGB, size limit)."""
    from core.image_io import limit_size

    settings = settings or get_settings()
    root = data_dir(settings)
    return lambda ref: limit_size(Image.open(root / ref).convert("RGB"), settings.api.max_image_side)
