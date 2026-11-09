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
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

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
        total=total_images,
    )
    elapsed = time.perf_counter() - start
    result = {**report.as_dict(), "elapsed_s": round(elapsed, 1), "collection": settings.qdrant.collection,
              "collection_points": indexer.count()}
    out = PROJECT_ROOT / "results" / f"index_report_{settings.qdrant.collection}.json"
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

    if args.cmd == "download":
        lookbench.download()
    elif args.cmd == "prepare":
        lookbench.prepare(args.noise_limit)
    else:
        cmd_index(args)


if __name__ == "__main__":
    sys.exit(main())
