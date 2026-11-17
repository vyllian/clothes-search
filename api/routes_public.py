"""Public endpoints: two-step and one-step search, health, catalog images."""

from __future__ import annotations

import base64
import io
import logging
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from api.errors import ApiError
from api.params import parse_box, parse_item_id, parse_json_object, parse_k, read_upload
from api.schemas import DetectedItem, DetectResponse, FilterOptions, HealthResponse, SearchResponse
from api.services import Services
from core.detector import select_detection
from core.search import build_filter
from core.timing import StageTimer

logger = logging.getLogger("api.search")
router = APIRouter()


def _services(request: Request) -> Services:
    return request.app.state.services


def _thumbnail(services: Services, image, detection) -> str:
    item = services.pipeline.extract(image, detection)
    size = services.settings.api.thumbnail_size
    item.thumbnail((size, size))
    buf = io.BytesIO()
    item.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@router.post("/detect", response_model=DetectResponse, tags=["search"], summary="Step 1: detect clothing items on a photo")
def detect(request: Request, file: UploadFile = File(..., description="JPEG or PNG photo")):
    """Detects clothing items and returns them for the user to choose from (e.g. a dropdown).

    Items outside the system scope (bags, glasses, belts, ...) are not offered. The returned
    `image_id` + chosen `item_id` (or `"full"` for the whole photo) are then passed to `POST /search`.
    """
    services = _services(request)
    start = time.perf_counter()
    image = read_upload(file, services.settings)
    with services.model_lock:
        detections = services.pipeline.detect(image)  # out-of-scope items already dropped
        items = [
            DetectedItem(
                item_id=i,
                category=d.category,
                label=d.category.capitalize(),
                detector_class=d.class_name,
                confidence=round(d.confidence, 4),
                box=[round(v, 1) for v in d.box],
                thumbnail=_thumbnail(services, image, d),
            )
            for i, d in enumerate(detections)
        ]
    default = select_detection(detections, services.settings.detector.selection_policy)
    image_id = services.cache.put(image, detections)
    elapsed = (time.perf_counter() - start) * 1000
    logger.info("detect: %d items in %.0f ms", len(detections), elapsed)
    return DetectResponse(
        image_id=image_id,
        expires_in_s=services.settings.api.detection_cache_ttl_s,
        image_size=list(image.size),
        items=items,
        default_item_id=next((i for i, d in enumerate(detections) if d is default), None),
        processing_time_ms=round(elapsed, 1),
    )


@router.post("/search", response_model=SearchResponse, tags=["search"], summary="Search similar products by photo")
def search(
    request: Request,
    file: UploadFile | None = File(None, description="One-step mode: JPEG or PNG photo"),
    image_id: str | None = Form(None, description="Two-step mode: image_id from POST /detect"),
    item_id: str | None = Form(None, description='Two-step mode: item_id from POST /detect, or "full" for the whole photo'),
    box: str | None = Form(None, description="Optional client-selected region, JSON [x1, y1, x2, y2]"),
    k: int | None = Form(None, description="Number of results (default from config)"),
    filters: str | None = Form(None, description='JSON, e.g. {"category": "dress", "color": ["black"], "price": {"lte": 100}}'),
):
    """Returns up to K catalog products most similar to the selected item.

    - **One-step**: `file` (+ optional `box`). The detector picks the most confident in-scope item;
      if nothing is detected, the whole photo is used.
    - **Two-step**: `image_id` + `item_id` from `POST /detect` (no re-upload, no second detection).

    Filters restrict the search space during the HNSW search (not post-filtering).
    """
    services = _services(request)
    settings = services.settings
    start = time.perf_counter()

    # Cheap validation first, before running models.
    if (file is None) == (image_id is None):
        raise ApiError(400, "invalid_request", "Provide exactly one of 'file' (one-step) or 'image_id' (two-step)")
    k_val = parse_k(k, settings)
    filter_obj = parse_json_object(filters, "filters")
    build_filter(filter_obj, settings.search.filter_fields)  # raises FilterError -> 400
    box_val = parse_box(box)
    item = parse_item_id(item_id)
    if item is not None and image_id is None:
        raise ApiError(400, "invalid_request", "'item_id' requires 'image_id' from POST /detect")

    timer = StageTimer()
    kwargs: dict = {"box": box_val}
    if image_id is not None:
        cached = services.cache.get(image_id)
        if cached is None:
            raise ApiError(404, "image_not_found", "Unknown or expired image_id; call POST /detect again")
        image = cached.image
        kwargs["detections"] = cached.detections
        if item == "full":
            kwargs["full_image"] = True
        elif item is not None:
            if item >= len(cached.detections):
                raise ApiError(400, "invalid_request", f"'item_id' must be < {len(cached.detections)} (items detected on this photo)")
            kwargs["item_index"] = item
    else:
        with timer.stage("decode"):
            image = read_upload(file, settings)

    with services.model_lock:
        result = services.pipeline.process(image, **kwargs)
        query, query_category = services.pipeline.query_vector(result.vector, result.detection.used_class)
    timer.stages.update(result.timings)

    with timer.stage("search"):
        hits = services.searcher.search(query, k=k_val, filters=filter_obj, query_category=query_category)

    elapsed = (time.perf_counter() - start) * 1000
    logger.info(
        "search: mode=%s k=%d filters=%s results=%d total=%.0fms stages=%s",
        "two-step" if image_id else "one-step", k_val, filter_obj, len(hits), elapsed, timer.as_dict(),
    )
    return SearchResponse(
        results=[h.as_dict() for h in hits],
        detection=result.detection.as_dict(),
        processing_time_ms=round(elapsed, 1),
        timings_ms=timer.as_dict(),
    )


@router.get("/filters", response_model=FilterOptions, tags=["search"], summary="Filter values present in the catalog")
def filter_options(request: Request):
    """Values for the search filters (e.g. dropdowns in a UI): keyword fields with the values that
    occur in the catalog and numeric fields with their range. Bool fields are not listed."""
    services = _services(request)
    settings = services.settings
    values: dict[str, list[str]] = {}
    ranges: dict[str, list[float]] = {}
    if services.indexer.collection_exists():
        for name, ftype in settings.search.filter_fields.items():
            if ftype == "keyword":
                values[name] = services.indexer.field_values(name)
            elif ftype in ("float", "integer"):
                bounds = services.indexer.field_range(name)
                if bounds is not None:
                    ranges[name] = list(bounds)
    return FilterOptions(values=values, ranges=ranges, collection=settings.qdrant.collection,
                         embedding_model=settings.embedding.model_name,
                         finetuned_weights=settings.embedding.finetuned_weights)


@router.get("/health", response_model=HealthResponse, tags=["service"], summary="Service and Qdrant status")
def health(request: Request):
    services = _services(request)
    settings = services.settings
    qdrant: dict = {"url": settings.qdrant.url, "collection": settings.qdrant.collection}
    try:
        exists = services.indexer.collection_exists()
        qdrant.update(status="ok" if exists else "no_collection", points=services.indexer.count() if exists else 0)
    except Exception as e:  # noqa: BLE001
        qdrant.update(status="unavailable", error=str(e)[:200])
    pipeline = services.pipeline
    components = {
        "api": {"status": "ok"},
        "qdrant": qdrant,
        "models": {
            "status": "ok",
            "embedding_model": settings.embedding.model_name,
            "dim": pipeline.dim,
            "detector": settings.detector.weights_path if pipeline.detector is not None else None,
        },
        "detection_cache": {"items": len(services.cache)},
    }
    status = "ok" if qdrant["status"] == "ok" else "degraded"
    body = HealthResponse(status=status, components=components)
    if status != "ok":
        return JSONResponse(status_code=503, content=body.model_dump())
    return body


@router.get("/images/{path:path}", tags=["service"], summary="Catalog image by its image_url")
def catalog_image(request: Request, path: str):
    """Serves catalog/uploaded product images referenced by `metadata.image_url`."""
    settings = _services(request).settings
    root = settings.resolve_path(settings.catalog.data_dir).resolve()
    if not (path.startswith("catalog/images/") or path.startswith("uploads/")):
        raise ApiError(404, "not_found", "Image not found")
    target = (root / path).resolve()
    if root not in target.parents or not target.is_file():
        raise ApiError(404, "not_found", "Image not found")
    return FileResponse(Path(target))

