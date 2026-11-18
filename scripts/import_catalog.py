"""Catalog import from LookBench (https://huggingface.co/datasets/srpone/look-bench).

Steps:

  download – downloads the pinned LookBench files (real_streetlook + one noise shard).
  prepare  – normalizes annotations, writes catalog products (studio product photos) and test
             queries (street photos with known target product) to data/catalog and data/queries,
             plus data/manifest.json with the seed and source revision.
  index    – runs every catalog image through the shared pipeline (detector -> embedding) and
             upserts it into Qdrant. Idempotent; --skip-existing makes interrupted runs resumable.

Usage:
  uv run python -m scripts.import_catalog download
  uv run python -m scripts.import_catalog prepare [--noise-limit N]
  uv run python -m scripts.import_catalog index [--recreate] [--skip-existing] [--limit N]
  uv run python -m scripts.import_catalog clone --source products --target products_hnsw
  uv run python -m scripts.import_catalog classify [--collection products]

Real shop catalog (H&M + Myntra), embedded on a Kaggle GPU (training/kaggle_shops.ipynb):
  $env:CS_CATALOG__DATA_DIR="data/shops"; $env:CS_QDRANT__COLLECTION="shops_ft"
  uv run python -m scripts.import_catalog prepare-shops --search-root /kaggle/input     # on Kaggle
  uv run python -m scripts.import_catalog index --no-synthetic --export-dir vectors      # on Kaggle
  uv run python -m scripts.import_catalog load --dir data/shops/vectors --recreate      # locally

DeepFashion2 (unpacked manually to data/deepfashion2/raw/<split>/{image,annos}):
  $env:CS_CATALOG__DATA_DIR="data/deepfashion2"; $env:CS_QDRANT__COLLECTION="df2_products"
  uv run python -m scripts.import_catalog prepare-df2 --split validation [--max-queries 2000]
  uv run python -m scripts.import_catalog index --recreate
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from core import lookbench
from core.config import PROJECT_ROOT, get_settings

logger = logging.getLogger("import_catalog")


def cmd_index(args: argparse.Namespace) -> None:
    from core.indexer import Indexer, create_client
    from core.ingest import ingest_products
    from core.pipeline import VisionPipeline

    settings = get_settings()
    products = lookbench.load_products(args.limit)
    total_images = sum(len(p.images) for p in products)
    logger.info("Indexing %d products / %d images into '%s'", len(products), total_images, settings.qdrant.collection)

    pipeline = VisionPipeline.from_settings(settings)
    if args.export_dir:  # no Qdrant: write vectors + payloads to files (load them later with `load`)
        from core.indexer import FileIndexer

        indexer = FileIndexer(args.export_dir, settings)
    else:
        indexer = Indexer(create_client(settings), settings)
    indexer.ensure_collection(pipeline.dim, recreate=args.recreate)

    start = time.perf_counter()
    report = ingest_products(
        products,
        pipeline,
        indexer,
        load_image=lookbench.image_loader(settings),
        seed=settings.catalog.seed,
        batch_size=settings.embedding.batch_size,
        skip_existing=args.skip_existing,
        add_synthetic=not args.no_synthetic,
        total=total_images,
    )
    elapsed = time.perf_counter() - start
    result = {**report.as_dict(), "elapsed_s": round(elapsed, 1), "collection": settings.qdrant.collection,
              "collection_points": indexer.count()}
    name = "export" if args.export_dir else settings.qdrant.collection
    out = (Path(args.export_dir) if args.export_dir else PROJECT_ROOT / "results") / f"index_report_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "Done: %d images indexed, %d skipped, %d errors in %.0fs (collection: %d points). Report: %s",
        report.indexed_images, report.skipped_images, len(report.errors), elapsed, result["collection_points"], out,
    )


def cmd_load(args: argparse.Namespace) -> None:
    """Upserts vectors exported by `index --export-dir` (e.g. computed on a Kaggle GPU) into Qdrant."""
    from core.indexer import Indexer, create_client, load_exported

    settings = get_settings()
    indexer = Indexer(create_client(settings), settings)
    start = time.perf_counter()
    n = load_exported(args.dir, indexer, recreate=args.recreate)
    logger.info("Loaded %d points from %s into '%s' in %.0fs (collection: %d points)",
                n, args.dir, settings.qdrant.collection, time.perf_counter() - start, indexer.count())


def cmd_prepare_shops(args: argparse.Namespace) -> None:
    from core import shops

    root = Path(args.search_root) if args.search_root else None
    hm = Path(args.hm) if args.hm else (shops.find_source(root, "articles.csv") if root else None)
    myntra = Path(args.myntra) if args.myntra else (shops.find_source(root, "styles.csv") if root else None)
    logger.info("H&M: %s; Myntra: %s", hm, myntra)
    manifest = shops.prepare(hm, myntra, args.max_per_source, args.max_side, args.workers)
    print(json.dumps({k: v for k, v in manifest.items() if k != "categories"}, indent=2, ensure_ascii=False))


def cmd_clone(args: argparse.Namespace) -> None:
    """Copies an indexed collection (vectors + payload) into a new one with forced HNSW indexing.

    With Qdrant defaults a catalog of ~10k images is searched exactly (segments are below the
    HNSW thresholds); the clone lets the evaluation measure the effect of approximate search.
    """
    from qdrant_client import models

    from core.indexer import create_client

    settings = get_settings()
    client = create_client(settings)
    src = client.get_collection(args.source)
    if client.collection_exists(args.target):
        client.delete_collection(args.target)
    client.create_collection(
        args.target,
        vectors_config=models.VectorParams(size=src.config.params.vectors.size, distance=models.Distance.DOT),
        hnsw_config=models.HnswConfigDiff(full_scan_threshold=10),  # minimum allowed (KB)
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10),
    )
    for field, schema in (src.payload_schema or {}).items():
        client.create_payload_index(args.target, field, field_schema=schema.data_type, wait=True)
    offset, copied = None, 0
    while True:
        points, offset = client.scroll(args.source, limit=1000, offset=offset, with_payload=True, with_vectors=True)
        if points:
            client.upsert(args.target, points=[models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points])
            copied += len(points)
        if offset is None:
            break
    while True:
        info = client.get_collection(args.target)
        if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= copied:
            break
        time.sleep(2)
    logger.info("Cloned %d points %s -> %s (HNSW indexed: %d)", copied, args.source, args.target, info.indexed_vectors_count)


def cmd_classify(args: argparse.Namespace) -> None:
    """Zero-shot category for every image of an existing collection (payload `predicted_category`).

    New imports fill the field during indexing; this backfills collections indexed before. Uses the
    stored vectors and the text encoder only (no image re-processing). Also reports the agreement
    with the annotated category on labeled products.
    """
    from collections import Counter, defaultdict

    import numpy as np
    from qdrant_client import models

    from core.categories import normalize_category
    from core.embedder import ImageEmbedder
    from core.indexer import create_client
    from core.pipeline import VisionPipeline

    settings = get_settings()
    collection = args.collection or settings.qdrant.collection
    field = settings.retrieval.catalog_category_field
    ft = settings.embedding.finetuned_weights
    embedder = ImageEmbedder(settings.embedding.model_name, settings.embedding.pretrained, settings.resolve_device(),
                             finetuned_weights=str(settings.resolve_path(ft)) if ft else None)
    pipeline = VisionPipeline(embedder, None, settings)
    client = create_client(settings)

    by_category: dict[str, list] = defaultdict(list)
    agree = Counter()
    offset = None
    while True:
        points, offset = client.scroll(collection, limit=1000, offset=offset, with_payload=True, with_vectors=True)
        if points:
            cats = pipeline.classify(np.asarray([p.vector for p in points], dtype=np.float32))
            for p, cat in zip(points, cats):
                by_category[cat].append(p.id)
                gold = (p.payload or {}).get("category")
                if gold:
                    agree["labeled"] += 1
                    agree["exact"] += cat == normalize_category(gold)
        if offset is None:
            break
    for cat, ids in by_category.items():
        for i in range(0, len(ids), 1000):
            client.set_payload(collection, payload={field: cat}, points=ids[i : i + 1000], wait=True)
    client.create_payload_index(collection, field, field_schema=models.PayloadSchemaType.KEYWORD, wait=True)
    n = sum(len(v) for v in by_category.values())
    acc = agree["exact"] / agree["labeled"] if agree["labeled"] else 0.0
    result = {"collection": collection, "points": n, "labeled_points": agree["labeled"], "zero_shot_accuracy_on_labeled": round(acc, 4),
              "distribution": {c: len(v) for c, v in sorted(by_category.items(), key=lambda x: -len(x[1]))}}
    out = PROJECT_ROOT / "results" / f"classify_report_{collection}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Classified %d points in '%s'; zero-shot accuracy on labeled images %.3f. Report: %s", n, collection, acc, out)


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
    p.add_argument("--export-dir", default=None, help="write vectors + payloads to this folder instead of Qdrant")
    p.add_argument("--no-synthetic", action="store_true", help="do not generate missing brand/price (real shop data)")
    p = sub.add_parser("load", help="upsert vectors exported with `index --export-dir` into Qdrant")
    p.add_argument("--dir", required=True)
    p.add_argument("--recreate", action="store_true")
    p = sub.add_parser("prepare-shops", help="build the real shop catalog (H&M + Myntra)")
    p.add_argument("--hm", default=None, help="folder with H&M articles.csv and images/")
    p.add_argument("--myntra", default=None, help="folder with Myntra styles.csv, styles/ and images/")
    p.add_argument("--search-root", default=None, help="find both sources under this folder (e.g. /kaggle/input)")
    p.add_argument("--max-per-source", type=int, default=None, help="seeded sample of N products per source")
    p.add_argument("--max-side", type=int, default=512, help="longer side of the copied catalog images")
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("clone", help="copy a collection into one with forced HNSW indexing")
    p.add_argument("--source", default="products")
    p.add_argument("--target", default="products_hnsw")
    p = sub.add_parser("prepare-df2", help="build catalog + queries from an unpacked DeepFashion2 split")
    p.add_argument("--split", default="validation")
    p.add_argument("--max-queries", type=int, default=None, help="seeded sample of consumer queries (default: all)")
    p = sub.add_parser("classify", help="backfill zero-shot predicted_category for an existing collection")
    p.add_argument("--collection", default=None)
    args = parser.parse_args(argv)

    if args.cmd == "classify":
        cmd_classify(args)
    elif args.cmd == "prepare-df2":
        from core import deepfashion2

        deepfashion2.prepare(args.split, args.max_queries)
    elif args.cmd == "download":
        lookbench.download()
    elif args.cmd == "prepare":
        lookbench.prepare(args.noise_limit)
    elif args.cmd == "clone":
        cmd_clone(args)
    elif args.cmd == "load":
        cmd_load(args)
    elif args.cmd == "prepare-shops":
        cmd_prepare_shops(args)
    else:
        cmd_index(args)


if __name__ == "__main__":
    sys.exit(main())
