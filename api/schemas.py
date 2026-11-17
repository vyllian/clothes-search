"""Response models (also document the API in /docs)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DetectionOut(BaseModel):
    found: bool
    boxes: list[list[float]] = Field(description="All detected item boxes [x1, y1, x2, y2] in original image pixels")
    used_box: list[float] | None = Field(description="Box of the item that was embedded; null = full image")
    classes: list[str] = []
    used_class: str | None = None
    category_hint_matched: bool | None = None


class SearchResult(BaseModel):
    product_id: str
    score: float = Field(description="Dot product of L2-normalized vectors (= cosine similarity)")
    metadata: dict


class SearchResponse(BaseModel):
    results: list[SearchResult]
    detection: DetectionOut
    processing_time_ms: float
    timings_ms: dict[str, float] = Field(description="Per-stage durations: detection, extraction, embedding, search")


class DetectedItem(BaseModel):
    item_id: int = Field(description="Pass as `item_id` to POST /search together with `image_id`")
    category: str = Field(description="Canonical catalog category")
    label: str = Field(description="Human-readable label for a dropdown")
    detector_class: str
    confidence: float
    box: list[float]
    thumbnail: str | None = Field(None, description="data:image/jpeg;base64,... cut-out of the item")


class DetectResponse(BaseModel):
    image_id: str = Field(description="Reference to the uploaded photo for POST /search (expires after expires_in_s)")
    expires_in_s: int
    image_size: list[int]
    items: list[DetectedItem] = Field(description="In-scope items, most confident first. Empty -> search the full photo")
    default_item_id: int | None = Field(description="Item used by one-step search when nothing is selected")
    processing_time_ms: float


class ProductOut(BaseModel):
    product_id: str
    status: Literal["created", "updated", "deleted"]
    indexed_images: int = 0
    deleted_images: int = 0


class ImportRequest(BaseModel):
    source: Literal["lookbench"] = "lookbench"
    limit: int | None = Field(None, ge=1, description="Index only the first N products")
    noise_limit: int | None = Field(None, ge=0, description="Distractor products when preparing the dataset")
    skip_existing: bool = True


class ImportResponse(BaseModel):
    source: str
    indexed_products: int
    indexed_images: int
    skipped_images: int
    errors: list[dict]
    elapsed_s: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    components: dict


class FilterOptions(BaseModel):
    values: dict[str, list[str]] = Field(description="Keyword filter fields -> values present in the catalog, most frequent first")
    ranges: dict[str, list[float]] = Field(description="Numeric filter fields -> [min, max] in the catalog")
    collection: str
    embedding_model: str
    finetuned_weights: str | None = Field(None, description="Fine-tuned image encoder weights, null = base model")
