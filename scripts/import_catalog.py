"""Catalog import from LookBench (https://huggingface.co/datasets/srpone/look-bench).

Two steps:

  prepare  – reads the dataset parquet files, normalizes annotations, writes catalog products
             (studio product photos) and test queries (street photos with known target product)
             to data/catalog and data/queries, plus a manifest with the seed and source revision.
  index    – runs every catalog image through the shared pipeline (detector -> embedding) and
             upserts it into Qdrant. Idempotent; --skip-existing makes interrupted runs resumable.

Usage:
  uv run python -m scripts.import_catalog download
  uv run python -m scripts.import_catalog prepare --noise-limit 6361
  uv run python -m scripts.import_catalog index [--recreate] [--skip-existing] [--limit N]
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from core.catalog import MATERIALS, STYLES, normalize_category, pick_vocab, split_attributes
from core.config import PROJECT_ROOT, get_settings

logger = logging.getLogger("import_catalog")

HF_REPO = "srpone/look-bench"
HF_REVISION = "151449aa3a906899f29fd3e0a81a21e83a48c569"  # pinned for reproducibility
SUBSET = "real_streetlook"
FILES = [
    f"v20251201/{SUBSET}/query.parquet",
    f"v20251201/{SUBSET}/gallery.parquet",
    "v20251201/noise/noise_00000.parquet",
    "v20251201/version_info.json",
]


def data_dir() -> Path:
    return get_settings().resolve_path(get_settings().catalog.data_dir)


def raw_dir() -> Path:
    return data_dir() / "lookbench"


# --- download -------------------------------------------------------------------------------


def cmd_download(args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download

    for f in FILES:
        path = hf_hub_download(HF_REPO, f, repo_type="dataset", revision=HF_REVISION, local_dir=raw_dir())
        logger.info("Downloaded %s", path)


# --- prepare --------------------------------------------------------------------------------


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


def _rel(path: Path) -> str:
    return path.relative_to(data_dir()).as_posix()


def cmd_prepare(args: argparse.Namespace) -> None:
    settings = get_settings()
    seed = settings.catalog.seed
    excluded = {c.lower() for c in settings.catalog.excluded_categories}
    base = raw_dir() / "v20251201"

    cat_dir, q_dir = data_dir() / "catalog", data_dir() / "queries"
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
        images = []
        for k, (_, row) in enumerate(rows.iterrows()):
            images.append(_rel(_save_image(row["raw_image"]["bytes"], cat_dir / "images" / f"{product_id}_{k}")))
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
    if args.noise_limit is not None and args.noise_limit < len(noise):
        noise = noise.sample(n=args.noise_limit, random_state=seed).sort_index()
    for _, row in noise.iterrows():
        product_id = f"lb-noise-{row['item_ID']}"
        img = _rel(_save_image(row["image"]["bytes"], cat_dir / "images" / product_id))
        products.append({
            "product_id": product_id,
            "images": [img],
            "metadata": {"source_dataset": "lookbench/noise", "image_url": img},
        })

    with (cat_dir / "products.jsonl").open("w", encoding="utf-8") as f:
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
        key = hash(raw_bytes)
        if key not in raw_saved:  # several queries share the same outfit photo
            raw_saved[key] = _rel(_save_image(raw_bytes, q_dir / "images" / f"photo_{len(raw_saved):04d}"))
        crop = _rel(_save_image(row["image"]["bytes"], q_dir / "images" / f"crop_{row['item_ID']}"))
        queries.append({
            "query_id": f"lbq-{row['item_ID']}",
            "target_product_id": target,
            "image": raw_saved[key],
            "crop": crop,
            "bbox": _parse_bbox(row["bbox"]),
            "category": normalize_category(row["category"]),
            "category_raw": row["category"],
        })

    # Fixed split: 100 queries for latency benchmark ("dev"); evaluation uses all queries.
    rng = np.random.default_rng(seed)
    dev_idx = set(rng.choice(len(queries), size=min(100, len(queries)), replace=False).tolist())
    for i, q in enumerate(queries):
        q["benchmark"] = i in dev_idx
    with (q_dir / "queries.jsonl").open("w", encoding="utf-8") as f:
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
        "benchmark_queries": len(dev_idx),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (data_dir() / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Prepared: %s", json.dumps(manifest))


# --- index ----------------------------------------------------------------------------------


def load_products(limit: int | None = None):
    from core.ingest import ProductSpec

    products = []
    with (data_dir() / "catalog" / "products.jsonl").open(encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            products.append(ProductSpec(p["product_id"], p["images"], p["metadata"]))
            if limit and len(products) >= limit:
                break
    return products


def cmd_index(args: argparse.Namespace) -> None:
    from core.indexer import Indexer, create_client
    from core.ingest import ingest_products
    from core.pipeline import VisionPipeline

    settings = get_settings()
    products = load_products(args.limit)
    total_images = sum(len(p.images) for p in products)
    logger.info("Indexing %d products / %d images", len(products), total_images)

    pipeline = VisionPipeline.from_settings(settings)
    indexer = Indexer(create_client(settings), settings)
    indexer.ensure_collection(pipeline.dim, recreate=args.recreate)

    root = data_dir()
    start = time.perf_counter()
    report = ingest_products(
        products,
        pipeline,
        indexer,
        load_image=lambda ref: Image.open(root / ref).convert("RGB"),
        seed=settings.catalog.seed,
        batch_size=settings.embedding.batch_size,
        skip_existing=args.skip_existing,
        total=total_images,
    )
    elapsed = time.perf_counter() - start
    result = {**report.as_dict(), "elapsed_s": round(elapsed, 1), "collection_points": indexer.count()}
    out = PROJECT_ROOT / "results" / "index_report.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "Done: %d images indexed, %d skipped, %d errors in %.0fs (collection: %d points). Report: %s",
        report.indexed_images, report.skipped_images, len(report.errors), elapsed, result["collection_points"], out,
    )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=get_settings().logging.level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="download pinned LookBench files")
    p = sub.add_parser("prepare", help="build catalog + queries from parquet files")
    p.add_argument("--noise-limit", type=int, default=None, help="number of distractor products (default: all in shard)")
    p = sub.add_parser("index", help="embed catalog images and upsert into Qdrant")
    p.add_argument("--recreate", action="store_true", help="drop and re-create the collection")
    p.add_argument("--skip-existing", action="store_true", help="skip images already in the collection")
    p.add_argument("--limit", type=int, default=None, help="index only the first N products")
    args = parser.parse_args(argv)
    {"download": cmd_download, "prepare": cmd_prepare, "index": cmd_index}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
