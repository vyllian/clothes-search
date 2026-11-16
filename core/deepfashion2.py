"""DeepFashion2 adapter (https://github.com/switchablenorms/DeepFashion2), consumer-to-shop retrieval.

The dataset is distributed by its authors after a request form (password-protected archives), so it
is not downloaded automatically: unpack it to `<data_dir>/raw/<split>/{image,annos}` (see README).

Annotation per image (`annos/000001.json`):
    {"source": "shop" | "user", "pair_id": 1,
     "item1": {"category_name": "long sleeve outwear", "style": 1, "bounding_box": [x1, y1, x2, y2], ...}, ...}

Protocol of the official retrieval task: a consumer (user) item and a shop item show the same product
when they have the same `pair_id` and the same `style` > 0.

- catalog products: shop items, product id `df2-<pair_id>-<style>` (several shop photos per product);
  shop items with style 0 are not matched to any consumer photo and stay in the catalog as distractors;
- test queries: consumer items with style > 0 whose product is in the catalog, with the annotated box.

The output layout is the same as for LookBench (`catalog/products.jsonl`, `queries/queries.jsonl`,
`manifest.json` under `catalog.data_dir`), so indexing, evaluation and the API work unchanged when
`catalog.data_dir` points to the DeepFashion2 directory (e.g. CS_CATALOG__DATA_DIR=data/deepfashion2).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from core.catalog import normalize_category
from core.config import Settings, get_settings

logger = logging.getLogger(__name__)

SOURCE = {"dataset": "DeepFashion2", "url": "https://github.com/switchablenorms/DeepFashion2"}


def raw_dir(split: str, settings: Settings | None = None) -> Path:
    from core.lookbench import data_dir  # lazy: training on Kaggle imports this module without qdrant_client

    return data_dir(settings) / "raw" / split


def is_available(split: str, settings: Settings | None = None) -> bool:
    d = raw_dir(split, settings)
    return (d / "image").is_dir() and (d / "annos").is_dir()


def _link(src: Path, dest: Path) -> None:
    """Hard link (no extra disk space on the same volume), copy as a fallback."""
    if dest.exists():
        return
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def _items(anno: dict) -> list[tuple[int, dict]]:
    return sorted(
        ((int(key[4:]), item) for key, item in anno.items() if key.startswith("item") and key[4:].isdigit()),
        key=lambda x: x[0],
    )


def iter_items(split_dir: Path):
    """Yields every annotated item of a split: dict with image path, source, pair_id, style, category, box, polygons."""
    for anno_path in sorted((split_dir / "annos").glob("*.json")):
        anno = json.loads(anno_path.read_text(encoding="utf-8"))
        image = split_dir / "image" / f"{anno_path.stem}.jpg"
        if not image.is_file():
            continue
        for idx, item in _items(anno):
            yield {
                "image": image, "name": anno_path.stem, "item": idx, "source": anno.get("source"),
                "pair_id": int(anno.get("pair_id", 0)), "style": int(item.get("style", 0)),
                "category": normalize_category(item.get("category_name")), "category_raw": item.get("category_name"),
                "bbox": [float(v) for v in item["bounding_box"]], "segmentation": item.get("segmentation") or [],
            }


def item_mask(polygons: list[list[float]], size: tuple[int, int]) -> np.ndarray | None:
    """Boolean mask (h, w) from DeepFashion2 polygons [x1, y1, x2, y2, ...]."""
    from PIL import Image, ImageDraw

    polys = [p for p in polygons if len(p) >= 6]
    if not polys:
        return None
    canvas = Image.new("L", size, 0)
    draw = ImageDraw.Draw(canvas)
    for p in polys:
        draw.polygon([(p[i], p[i + 1]) for i in range(0, len(p) - 1, 2)], fill=1)
    return np.asarray(canvas, dtype=bool)


def prepare(split: str = "validation", max_queries: int | None = None, settings: Settings | None = None) -> dict:
    """Builds the catalog (shop items) and test queries (consumer items) from one DeepFashion2 split."""
    from core.lookbench import data_dir, products_file, queries_file

    settings = settings or get_settings()
    seed = settings.catalog.seed
    excluded = {c.lower() for c in settings.catalog.excluded_categories}
    root = data_dir(settings)
    src = raw_dir(split, settings)
    if not is_available(split, settings):
        raise FileNotFoundError(f"DeepFashion2 '{split}' not found: expected {src / 'image'} and {src / 'annos'}")

    cat_dir, q_dir = root / "catalog" / "images", root / "queries" / "images"
    cat_dir.mkdir(parents=True, exist_ok=True)
    q_dir.mkdir(parents=True, exist_ok=True)

    shop: dict[str, dict] = {}  # product_id -> product
    consumer: list[dict] = []
    images_seen: set[str] = set()
    for entry in iter_items(src):
        images_seen.add(entry["name"])
        if entry["category"] in excluded:
            continue
        pair_id, style, name, idx = entry["pair_id"], entry["style"], entry["name"], entry["item"]
        if entry["source"] == "shop":
            pid = f"df2-{pair_id}-{style}" if style > 0 else f"df2-{pair_id}-s0-{name}-{idx}"
            product = shop.setdefault(pid, {"product_id": pid, "entries": []})
            product["entries"].append(entry)
        elif style > 0:
            consumer.append(entry)
    n_images = len(images_seen)

    products = []
    for pid, product in shop.items():
        images = []
        for e in product["entries"]:
            ref = f"catalog/images/{e['name']}.jpg"
            _link(e["image"], root / ref)
            if ref not in images:
                images.append(ref)
        first = product["entries"][0]
        products.append({
            "product_id": pid,
            "images": images,
            "metadata": {
                "category": first["category"],
                "category_raw": first["category_raw"],
                "source_dataset": f"deepfashion2/{split}",
                "matchable": first["style"] > 0,
                "image_url": images[0],
            },
        })

    queries = []
    for e in consumer:
        target = f"df2-{e['pair_id']}-{e['style']}"
        if target not in shop:
            continue
        ref = f"queries/images/{e['name']}.jpg"
        queries.append({
            "query_id": f"df2q-{e['name']}-{e['item']}",
            "target_product_id": target,
            "image": ref,
            "bbox": e["bbox"],
            "category": e["category"],
            "category_raw": e["category_raw"],
            "_src": e["image"],
        })
    n_candidates = len(queries)
    rng = np.random.default_rng(seed)
    if max_queries is not None and max_queries < len(queries):
        keep = sorted(rng.choice(len(queries), size=max_queries, replace=False).tolist())
        queries = [queries[i] for i in keep]
    for q in queries:
        _link(q.pop("_src"), root / q["image"])
    bench_idx = set(rng.choice(len(queries), size=min(100, len(queries)), replace=False).tolist()) if queries else set()
    for i, q in enumerate(queries):
        q["benchmark"] = i in bench_idx

    products_file(settings).parent.mkdir(parents=True, exist_ok=True)
    queries_file(settings).parent.mkdir(parents=True, exist_ok=True)
    with products_file(settings).open("w", encoding="utf-8") as f:
        for p in products:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with queries_file(settings).open("w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    per_category = defaultdict(int)
    for q in queries:
        per_category[q["category"]] += 1
    manifest = {
        "source": {**SOURCE, "repo": "DeepFashion2", "split": split, "revision": ""},
        "seed": seed,
        "excluded_categories": sorted(excluded),
        "split_images": n_images,
        "catalog_products": len(products),
        "catalog_products_labeled": sum(1 for p in products if p["metadata"]["matchable"]),
        "catalog_products_noise": sum(1 for p in products if not p["metadata"]["matchable"]),
        "catalog_images": sum(len(p["images"]) for p in products),
        "queries": len(queries),
        "query_candidates": n_candidates,
        "query_photos": len({q["image"] for q in queries}),
        "queries_per_category": dict(sorted(per_category.items(), key=lambda x: -x[1])),
        "benchmark_queries": len(bench_idx),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Prepared DeepFashion2 %s: %s", split, json.dumps(manifest))
    return manifest
