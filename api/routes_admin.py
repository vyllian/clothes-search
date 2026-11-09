"""Administrative endpoints (API key required): catalog management and batch import.

Catalog updates go through the same ingestion code as the batch import (detector -> embedding
-> Qdrant upsert), so new products become searchable immediately, without restarting the
service or retraining any model.
"""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile, status
from PIL import Image

from api.errors import ApiError
from api.params import RESERVED_METADATA_KEYS, parse_json_object, read_upload, validate_metadata
from api.schemas import ImportRequest, ImportResponse, ProductOut
from api.security import require_api_key
from api.services import Services
from core import lookbench
from core.ingest import ProductSpec, ingest_products

logger = logging.getLogger("api.admin")
router = APIRouter(dependencies=[Depends(require_api_key)], tags=["admin"])

# Payload fields computed at indexing time; they are recomputed when images change.
_COMPUTED_FIELDS = RESERVED_METADATA_KEYS | {"color_source"}


def _services(request: Request) -> Services:
    services: Services = request.app.state.services
    services.ensure_collection()
    return services


def _read_images(files: list[UploadFile], services: Services) -> list[Image.Image]:
    limit = services.settings.api.max_images_per_product
    if len(files) > limit:
        raise ApiError(400, "invalid_request", f"At most {limit} images per product")
    return [read_upload(f, services.settings) for f in files]


def _store_images(product_id: str, images: list[Image.Image], services: Services) -> list[str]:
    """Saves uploaded product images under data/uploads (served by GET /images/...)."""
    root = services.settings.resolve_path(services.settings.catalog.data_dir)
    folder = root / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    refs = []
    for i, img in enumerate(images):
        path = folder / f"{uuid.uuid5(uuid.NAMESPACE_URL, product_id).hex}_{i}.jpg"
        img.save(path, format="JPEG", quality=92)
        refs.append(path.relative_to(root).as_posix())
    return refs


def _index(product_id: str, images: list[Image.Image], metadata: dict, services: Services) -> int:
    refs = _store_images(product_id, images, services)
    metadata = {**metadata, "image_url": metadata.get("image_url") or refs[0]}
    by_ref = dict(zip(refs, images))
    report = ingest_products(
        [ProductSpec(product_id, refs, metadata)],
        services.pipeline,
        services.indexer,
        load_image=by_ref.__getitem__,
        seed=services.settings.catalog.seed,
        add_synthetic=False,  # real store data: never invent brand/price
        progress=False,
        model_lock=services.model_lock,
    )
    if report.errors:
        logger.error("Indexing %s failed: %s", product_id, report.errors)
        raise ApiError(503, "indexing_failed", f"Indexing failed: {report.errors[0].get('error')}")
    return report.indexed_images


@router.post("/products", response_model=ProductOut, status_code=status.HTTP_201_CREATED, summary="Add a product")
def add_product(
    request: Request,
    images: list[UploadFile] = File(..., description="One or more JPEG/PNG product photos"),
    metadata: str | None = Form(None, description='JSON, e.g. {"category": "coat", "color": "black", "brand": "X", "price": 99.9}'),
    product_id: str | None = Form(None, description="Optional id; generated if omitted"),
):
    services = _services(request)
    meta = validate_metadata(parse_json_object(metadata, "metadata") or {}, services.settings)
    pid = (product_id or "").strip() or f"p-{uuid.uuid4().hex[:12]}"
    if services.indexer.product_exists(pid):
        raise ApiError(409, "product_exists", f"Product '{pid}' already exists; use PUT /products/{pid}")
    imgs = _read_images(images, services)
    n = _index(pid, imgs, meta, services)
    logger.info("Product %s created (%d images)", pid, n)
    return ProductOut(product_id=pid, status="created", indexed_images=n)


@router.put("/products/{product_id}", response_model=ProductOut, summary="Update product images and/or metadata")
def update_product(
    request: Request,
    product_id: str,
    images: list[UploadFile] | None = File(None, description="New photos (replace all existing ones)"),
    metadata: str | None = Form(None, description="JSON with fields to set; a field set to null is removed"),
):
    services = _services(request)
    changes = validate_metadata(parse_json_object(metadata, "metadata") or {}, services.settings)
    if not images and not changes:
        raise ApiError(400, "invalid_request", "Provide new 'images' and/or 'metadata'")
    current = services.indexer.get_product_payload(product_id)
    if current is None:
        raise ApiError(404, "product_not_found", f"Product '{product_id}' not found")

    if images:
        imgs = _read_images(images, services)
        base = {k: v for k, v in current.items() if k not in _COMPUTED_FIELDS and k != "image_url"}
        if current.get("color_source") == "estimated":
            base.pop("color", None)  # re-estimated from the new images
        merged = {k: v for k, v in {**base, **changes}.items() if v is not None}
        services.indexer.delete_product(product_id)
        n = _index(product_id, imgs, merged, services)
        return ProductOut(product_id=product_id, status="updated", indexed_images=n)

    to_set = {k: v for k, v in changes.items() if v is not None}
    to_remove = [k for k, v in changes.items() if v is None]
    if "color" in to_set:
        to_remove.append("color_source")  # explicitly provided, no longer estimated
    if to_set:
        services.indexer.update_payload(product_id, to_set)
    services.indexer.delete_payload_keys(product_id, to_remove)
    return ProductOut(product_id=product_id, status="updated")


@router.delete("/products/{product_id}", response_model=ProductOut, summary="Remove a product from the index")
def delete_product(request: Request, product_id: str):
    services = _services(request)
    deleted = services.indexer.delete_product(product_id)
    if not deleted:
        raise ApiError(404, "product_not_found", f"Product '{product_id}' not found")
    return ProductOut(product_id=product_id, status="deleted", deleted_images=deleted)


@router.post("/catalog/import", response_model=ImportResponse, summary="Batch indexing from a dataset")
def import_catalog(request: Request, body: ImportRequest):
    """Downloads/prepares the dataset if needed and indexes it (idempotent).

    Runs synchronously; for the full catalog (~1 h on CPU) prefer `scripts/import_catalog.py`.
    Searches keep working during the import (models are locked per batch only).
    """
    services = _services(request)
    settings = services.settings
    start = time.perf_counter()
    if not lookbench.is_prepared(settings):
        if not lookbench.is_downloaded(settings):
            lookbench.download(settings)
        lookbench.prepare(body.noise_limit, settings)
    products = lookbench.load_products(body.limit, settings)
    report = ingest_products(
        products,
        services.pipeline,
        services.indexer,
        load_image=lookbench.image_loader(settings),
        seed=settings.catalog.seed,
        batch_size=settings.embedding.batch_size,
        skip_existing=body.skip_existing,
        progress=False,
        model_lock=services.model_lock,
    )
    elapsed = time.perf_counter() - start
    logger.info("Import: %s in %.0fs", {k: v for k, v in report.as_dict().items() if k != "errors"}, elapsed)
    return ImportResponse(source=body.source, elapsed_s=round(elapsed, 1), **report.as_dict())
