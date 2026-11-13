"""Catalog ingestion: image -> pipeline (detector + embedder) -> payload -> indexer.

Shared by the batch import script and the admin API, so that catalog items are always
processed by exactly the same code path as user queries.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from tqdm import tqdm

from core.catalog import estimate_color, synthetic_fields
from core.indexer import Indexer, IndexItem, point_id
from core.pipeline import PipelineResult, VisionPipeline

logger = logging.getLogger(__name__)


@dataclass
class ProductSpec:
    product_id: str
    images: list[str]  # paths / references understood by the image loader
    metadata: dict = field(default_factory=dict)


@dataclass
class IngestReport:
    indexed_products: int = 0
    indexed_images: int = 0
    skipped_images: int = 0
    errors: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "indexed_products": self.indexed_products,
            "indexed_images": self.indexed_images,
            "skipped_images": self.skipped_images,
            "errors": self.errors,
        }


def build_payload(
    metadata: dict,
    result: PipelineResult,
    product_id: str,
    pipeline: VisionPipeline,
    seed: int,
    add_synthetic: bool = True,
    predicted_category: str | None = None,
) -> dict:
    payload = {k: v for k, v in metadata.items() if v is not None}
    if predicted_category:
        payload[pipeline.settings.retrieval.catalog_category_field] = predicted_category
    if "color" not in payload and result.item is not None:
        bg = tuple(pipeline.settings.detector.background_color) if result.detection.used_box else None
        color = estimate_color(result.item, background_color=bg)
        if color:
            payload["color"] = color
            payload["color_source"] = "estimated"
    if add_synthetic and ("brand" not in payload or "price" not in payload):
        synth = synthetic_fields(product_id, payload.get("category"), seed)
        generated = [f for f in ("brand", "price") if f not in payload]
        for f in generated:
            payload[f] = synth[f]
        payload["synthetic"] = True
        payload["synthetic_fields"] = generated
    payload["detection_found"] = result.detection.found
    payload["item_extracted"] = result.detection.used_box is not None
    if result.detection.used_class:
        payload["detection_class"] = result.detection.used_class
    emb = pipeline.settings.embedding
    payload["embedding_model"] = emb.model_name + (f" + {emb.finetuned_weights}" if emb.finetuned_weights else "")
    return payload


def _batched(it: Iterable, n: int) -> Iterator[list]:
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def ingest_products(
    products: Iterable[ProductSpec],
    pipeline: VisionPipeline,
    indexer: Indexer,
    load_image: Callable[[str], Image.Image],
    seed: int,
    batch_size: int = 16,
    skip_existing: bool = False,
    add_synthetic: bool = True,
    use_category_hint: bool = True,
    total: int | None = None,
    progress: bool = True,
    model_lock: AbstractContextManager | None = None,
) -> IngestReport:
    """Indexes products image by image in batches. Errors are collected, not raised.

    The known product category is passed to the detector as a hint, so that on a model photo
    of a blouse the blouse (not the trousers) is extracted.
    """
    report = IngestReport()
    tasks = ((p, i, ref) for p in products for i, ref in enumerate(p.images))
    done_products: set[str] = set()
    bar = tqdm(total=total, unit="img", disable=not progress)

    for batch in _batched(tasks, batch_size):
        batch_len = len(batch)
        if skip_existing:
            existing = indexer.existing_point_ids([point_id(p.product_id, i) for p, i, _ in batch])
            kept = [t for t in batch if point_id(t[0].product_id, t[1]) not in existing]
            report.skipped_images += len(batch) - len(kept)
            done_products.update(p.product_id for p, i, _ in batch if point_id(p.product_id, i) in existing)
            batch = kept

        loaded = []
        for p, i, ref in batch:
            try:
                loaded.append((p, i, load_image(ref)))
            except Exception as e:  # noqa: BLE001 - report and continue
                report.errors.append({"product_id": p.product_id, "image": ref, "error": f"load: {e}"})

        if loaded:
            try:
                # The lock serializes model inference with concurrent API requests (per batch,
                # so a long import does not block searches for its whole duration).
                with model_lock or nullcontext():
                    results = pipeline.process_batch(
                        [img for _, _, img in loaded],
                        category_hints=[p.metadata.get("category") for p, _, _ in loaded] if use_category_hint else None,
                    )
                predicted = pipeline.classify(np.stack([r.vector for r in results]))
                items = [
                    IndexItem(p.product_id, i, r.vector,
                              build_payload(p.metadata, r, p.product_id, pipeline, seed, add_synthetic, cat))
                    for (p, i, _), r, cat in zip(loaded, results, predicted)
                ]
                indexer.upsert(items)
                report.indexed_images += len(items)
                done_products.update(p.product_id for p, _, _ in loaded)
            except Exception as e:  # noqa: BLE001
                logger.exception("Batch failed")
                for p, i, _ in loaded:
                    report.errors.append({"product_id": p.product_id, "image_index": i, "error": f"index: {e}"})

        bar.update(batch_len)

    bar.close()
    report.indexed_products = len(done_products)
    return report
