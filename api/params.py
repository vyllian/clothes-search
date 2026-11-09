"""Parsing and validation of request parameters (multipart form fields are strings)."""

from __future__ import annotations

import json

from fastapi import UploadFile
from PIL import Image

from api.errors import ApiError
from core.config import Settings
from core.image_io import load_image

# Payload keys managed by the system; clients may not set them via metadata.
RESERVED_METADATA_KEYS = {"product_id", "image_index", "embedding_model", "detection_found", "detection_class", "item_extracted"}


def read_upload(file: UploadFile, settings: Settings) -> Image.Image:
    """Reads at most max+1 bytes (so huge uploads are rejected without buffering them) and decodes."""
    limit = settings.api.max_file_bytes
    data = file.file.read(limit + 1)
    return load_image(data, max_bytes=limit, max_pixels=settings.api.max_image_pixels, max_side=settings.api.max_image_side)


def parse_json_object(value: str | None, name: str) -> dict | None:
    if value is None or value.strip() == "":
        return None
    try:
        obj = json.loads(value)
    except json.JSONDecodeError as e:
        raise ApiError(400, "invalid_request", f"'{name}' is not valid JSON: {e.msg}") from e
    if not isinstance(obj, dict):
        raise ApiError(400, "invalid_request", f"'{name}' must be a JSON object")
    return obj


def parse_k(value: int | None, settings: Settings) -> int:
    k = settings.search.default_k if value is None else value
    if not 1 <= k <= settings.search.max_k:
        raise ApiError(400, "invalid_request", f"'k' must be between 1 and {settings.search.max_k}")
    return k


def parse_box(value: str | None) -> tuple[float, float, float, float] | None:
    if value is None or value.strip() == "":
        return None
    try:
        box = json.loads(value)
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
            raise ValueError
    except (json.JSONDecodeError, ValueError) as e:
        raise ApiError(400, "invalid_request", "'box' must be a JSON array [x1, y1, x2, y2]") from e
    x1, y1, x2, y2 = (float(v) for v in box)
    if x2 <= x1 or y2 <= y1:
        raise ApiError(400, "invalid_request", "'box' must satisfy x2 > x1 and y2 > y1")
    return x1, y1, x2, y2


def parse_item_id(value: str | None) -> int | str | None:
    """`item_id` is a detected item index or "full" (search by the whole photo)."""
    if value is None or value.strip() == "":
        return None
    if value.strip().lower() == "full":
        return "full"
    try:
        item = int(value)
    except ValueError as e:
        raise ApiError(400, "invalid_request", "'item_id' must be an integer or \"full\"") from e
    if item < 0:
        raise ApiError(400, "invalid_request", "'item_id' must be >= 0")
    return item


def validate_metadata(metadata: dict, settings: Settings) -> dict:
    """Checks types of filterable fields; other fields are stored as given."""
    from core.search import FilterError, check_value

    bad = RESERVED_METADATA_KEYS & metadata.keys()
    if bad:
        raise ApiError(400, "invalid_metadata", f"Reserved metadata keys: {sorted(bad)}")
    for key, value in metadata.items():
        ftype = settings.search.filter_fields.get(key)
        if ftype is None or value is None:
            continue
        try:
            check_value(key, ftype, value)
        except FilterError as e:
            raise ApiError(400, "invalid_metadata", str(e)) from e
    return metadata
