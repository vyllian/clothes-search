"""Indexing module: writes products into Qdrant as points (id, vector, payload).

One product may have several catalog images; each image is a separate point carrying the
same `product_id` in its payload. Search groups results by `product_id`.
Point ids are deterministic (UUIDv5 of product id + image index), so re-indexing is idempotent.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterator, Sequence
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


class FileIndexer:
    """Drop-in replacement for `Indexer` during ingestion that writes points to files instead of Qdrant.

    Used to embed a large catalog on a GPU machine without a Qdrant server (Kaggle): every
    `upsert` appends one shard - `vectors_<n>.npy` (float16) + `points_<n>.jsonl` (product id, image
    index, payload) in the same order. Resumable: ids already written are reported by
    `existing_point_ids`. `load_exported` upserts the shards into a real collection.
    """

    def __init__(self, out_dir, settings: Settings):
        from pathlib import Path

        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.collection = f"file:{self.out}"
        self._ids: set[str] = set()
        self._shard = 0
        for f in sorted(self.out.glob("points_*.jsonl")):
            self._shard = max(self._shard, int(f.stem.split("_")[1]) + 1)
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    self._ids.add(point_id(rec["product_id"], rec["image_index"]))

    def ensure_collection(self, dim: int, recreate: bool = False) -> None:
        if recreate:
            for f in [*self.out.glob("points_*.jsonl"), *self.out.glob("vectors_*.npy")]:
                f.unlink()
            self._ids.clear()
            self._shard = 0
        (self.out / "info.json").write_text(json.dumps({"dim": dim}), encoding="utf-8")

    def upsert(self, items: Sequence[IndexItem], wait: bool = True) -> None:
        if not items:
            return
        name = f"{self._shard:05d}"
        np.save(self.out / f"vectors_{name}.npy", np.stack([np.asarray(it.vector, dtype=np.float16) for it in items]))
        with (self.out / f"points_{name}.jsonl").open("w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps({"product_id": it.product_id, "image_index": it.image_index, "payload": it.payload},
                                    ensure_ascii=False) + "\n")
        self._ids.update(point_id(it.product_id, it.image_index) for it in items)
        self._shard += 1

    def existing_point_ids(self, ids: Sequence[str]) -> set[str]:
        return {i for i in ids if i in self._ids}

    def count(self) -> int:
        return len(self._ids)


def iter_exported(export_dir) -> Iterator[list[IndexItem]]:
    """Shards written by `FileIndexer`, one list of items per shard (vectors re-normalized to unit length)."""
    from pathlib import Path

    root = Path(export_dir)
    for points_file in sorted(root.glob("points_*.jsonl")):
        vectors = np.load(root / f"vectors_{points_file.stem.split('_')[1]}.npy").astype(np.float32)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)  # float16 rounding
        with points_file.open(encoding="utf-8") as fh:
            recs = [json.loads(line) for line in fh]
        if len(recs) != len(vectors):
            raise ValueError(f"{points_file.name}: {len(recs)} points but {len(vectors)} vectors")
        yield [IndexItem(r["product_id"], r["image_index"], v, r["payload"]) for r, v in zip(recs, vectors)]


def load_exported(export_dir, indexer: Indexer, recreate: bool = False) -> int:
    """Upserts an export of `FileIndexer` into a Qdrant collection; returns the number of points."""
    from pathlib import Path

    info = json.loads((Path(export_dir) / "info.json").read_text(encoding="utf-8"))
    indexer.ensure_collection(int(info["dim"]), recreate=recreate)
    n = 0
    for items in iter_exported(export_dir):
        for i in range(0, len(items), 256):
            indexer.upsert(items[i:i + 256])
        n += len(items)
    return n
