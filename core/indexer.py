"""Indexing module: writes products into Qdrant as points (id, vector, payload).

One product may have several catalog images; each image is a separate point carrying the
same `product_id` in its payload. Search groups results by `product_id`.
Point ids are deterministic (UUIDv5 of product id + image index), so re-indexing is idempotent.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient, models

from core.config import Settings

logger = logging.getLogger(__name__)

_POINT_NAMESPACE = uuid.UUID("6f1c2a5e-8b7d-4c1e-9a3f-2d4b5c6e7f80")

_PAYLOAD_TYPES = {
    "keyword": models.PayloadSchemaType.KEYWORD,
    "float": models.PayloadSchemaType.FLOAT,
    "integer": models.PayloadSchemaType.INTEGER,
    "bool": models.PayloadSchemaType.BOOL,
}


class CollectionMismatchError(RuntimeError):
    """Existing collection is incompatible with the current embedding model."""


def point_id(product_id: str, image_index: int = 0) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{product_id}#{image_index}"))


def create_client(settings: Settings) -> QdrantClient:
    return QdrantClient(url=settings.qdrant.url, api_key=settings.qdrant.api_key, timeout=settings.qdrant.timeout_s)


@dataclass
class IndexItem:
    product_id: str
    image_index: int
    vector: np.ndarray
    payload: dict


class Indexer:
    def __init__(self, client: QdrantClient, settings: Settings):
        self.client = client
        self.settings = settings
        self.collection = settings.qdrant.collection

    def ensure_collection(self, dim: int, recreate: bool = False) -> None:
        """Creates the collection (dim from the model) and payload indexes; validates an existing one."""
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            logger.warning("Dropping collection %s", self.collection)
            self.client.delete_collection(self.collection)
            exists = False

        if exists:
            params = self.client.get_collection(self.collection).config.params.vectors
            if params.size != dim or params.distance != models.Distance.DOT:
                raise CollectionMismatchError(
                    f"Collection '{self.collection}' has size={params.size}, distance={params.distance}; "
                    f"model produces dim={dim} with DOT. Re-create the collection (--recreate) after changing the model."
                )
        else:
            hnsw = self.settings.qdrant.hnsw
            hnsw_kwargs = {
                k: v
                for k, v in {"m": hnsw.m, "ef_construct": hnsw.ef_construct, "full_scan_threshold": hnsw.full_scan_threshold_kb}.items()
                if v is not None
            }
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.DOT),
                hnsw_config=models.HnswConfigDiff(**hnsw_kwargs) if hnsw_kwargs else None,
                optimizers_config=(
                    models.OptimizersConfigDiff(indexing_threshold=hnsw.indexing_threshold_kb)
                    if hnsw.indexing_threshold_kb is not None else None
                ),
            )
            logger.info("Created collection %s (dim=%d, DOT, hnsw=%s, indexing_threshold=%s)", self.collection, dim,
                        hnsw_kwargs or "default", hnsw.indexing_threshold_kb or "default")

        self._ensure_payload_indexes()

    def _ensure_payload_indexes(self) -> None:
        existing = self.client.get_collection(self.collection).payload_schema or {}
        wanted = {"product_id": "keyword", **self.settings.search.filter_fields}
        for name, ftype in wanted.items():
            if name not in existing:
                self.client.create_payload_index(self.collection, name, field_schema=_PAYLOAD_TYPES[ftype], wait=True)
                logger.info("Created payload index %s (%s)", name, ftype)

    def upsert(self, items: Sequence[IndexItem], wait: bool = True) -> None:
        if not items:
            return
        points = [
            models.PointStruct(
                id=point_id(it.product_id, it.image_index),
                vector=np.asarray(it.vector, dtype=np.float32).tolist(),
                payload={**it.payload, "product_id": it.product_id, "image_index": it.image_index},
            )
            for it in items
        ]
        self.client.upsert(self.collection, points=points, wait=wait)

    def existing_point_ids(self, ids: Sequence[str]) -> set[str]:
        if not ids:
            return set()
        found = self.client.retrieve(self.collection, ids=list(ids), with_payload=False, with_vectors=False)
        return {str(p.id) for p in found}

    def _product_filter(self, product_id: str) -> models.Filter:
        return models.Filter(must=[models.FieldCondition(key="product_id", match=models.MatchValue(value=product_id))])

    def product_exists(self, product_id: str) -> bool:
        return self.client.count(self.collection, count_filter=self._product_filter(product_id), exact=True).count > 0

    def get_product_payload(self, product_id: str) -> dict | None:
        points, _ = self.client.scroll(self.collection, scroll_filter=self._product_filter(product_id), limit=1)
        return dict(points[0].payload) if points else None

    def delete_product(self, product_id: str) -> int:
        """Deletes all points (images) of a product. Returns the number of deleted points."""
        flt = self._product_filter(product_id)
        count = self.client.count(self.collection, count_filter=flt, exact=True).count
        if count:
            self.client.delete(self.collection, points_selector=models.FilterSelector(filter=flt), wait=True)
        return count

    def update_payload(self, product_id: str, metadata: dict) -> None:
        self.client.set_payload(self.collection, payload=metadata, points=self._product_filter(product_id), wait=True)

    def delete_payload_keys(self, product_id: str, keys: list[str]) -> None:
        if keys:
            self.client.delete_payload(self.collection, keys=keys, points=self._product_filter(product_id), wait=True)

    def collection_exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def field_values(self, field: str, limit: int = 100) -> list[str]:
        """Distinct values of an indexed keyword field, most frequent first (Qdrant facet)."""
        hits = self.client.facet(self.collection, key=field, limit=limit, exact=False).hits
        return [str(h.value) for h in hits]

    def field_range(self, field: str) -> tuple[float, float] | None:
        """Min and max of an indexed numeric field (ordered scroll), None if no point has it."""
        ends = []
        for direction in (models.Direction.ASC, models.Direction.DESC):
            points, _ = self.client.scroll(
                self.collection, limit=1, with_payload=[field], with_vectors=False,
                order_by=models.OrderBy(key=field, direction=direction),
            )
            if not points or points[0].payload.get(field) is None:
                return None
            ends.append(float(points[0].payload[field]))
        return ends[0], ends[1]
