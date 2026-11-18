"""Search module: query vector + filter condition -> ranked list of catalog products.

Filters are applied *inside* the HNSW search (Qdrant filtered search), restricting the search
space C_phi, not post-filtering the top-K. Results are grouped by product (a product may have
several catalog images), ordered by descending dot-product similarity.

Filter format (simple JSON):
    {"category": "dress", "color": ["black", "red"], "price": {"lte": 100}, "synthetic": false}
  - scalar          -> exact match
  - list of values  -> match any (keyword / integer fields)
  - {gt,gte,lt,lte} -> range (float / integer fields)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from core.categories import category_group
from core.config import Settings

logger = logging.getLogger(__name__)

RANGE_KEYS = {"gt", "gte", "lt", "lte"}
# Internal payload fields not returned as product metadata.
_INTERNAL_FIELDS = {"product_id", "image_index", "embedding_model", "predicted_category"}


class FilterError(ValueError):
    """Invalid filter expression (-> HTTP 400)."""


class SearchUnavailableError(RuntimeError):
    """Vector database is unreachable (-> HTTP 503)."""


def check_value(field: str, ftype: str, value) -> None:
    ok = {
        "keyword": isinstance(value, str),
        "bool": isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "float": isinstance(value, (int, float)) and not isinstance(value, bool),
    }[ftype]
    if not ok:
        raise FilterError(f"Invalid value for '{field}' ({ftype}): {value!r}")


def _condition(field: str, ftype: str, value) -> models.FieldCondition:
    if isinstance(value, dict):
        if ftype not in ("float", "integer"):
            raise FilterError(f"Range filter is only allowed for numeric fields, '{field}' is {ftype}")
        unknown = set(value) - RANGE_KEYS
        if unknown or not value:
            raise FilterError(f"Range for '{field}' must use keys {sorted(RANGE_KEYS)}, got {sorted(value)}")
        for v in value.values():
            check_value(field, "float", v)
        return models.FieldCondition(key=field, range=models.Range(**{k: float(v) for k, v in value.items()}))

    if isinstance(value, list):
        if not value:
            raise FilterError(f"Empty list for '{field}'")
        if ftype not in ("keyword", "integer"):
            raise FilterError(f"List filter is only allowed for keyword/integer fields, '{field}' is {ftype}")
        for v in value:
            check_value(field, ftype, v)
        return models.FieldCondition(key=field, match=models.MatchAny(any=list(value)))

    check_value(field, ftype, value)
    if ftype == "float":
        return models.FieldCondition(key=field, range=models.Range(gte=float(value), lte=float(value)))
    return models.FieldCondition(key=field, match=models.MatchValue(value=value))


def build_filter(filters: dict | None, allowed_fields: dict[str, str]) -> models.Filter | None:
    """Translates the simple JSON filter into a Qdrant filter (all conditions AND-ed)."""
    if not filters:
        return None
    if not isinstance(filters, dict):
        raise FilterError("Filters must be a JSON object")
    must = []
    for field, value in filters.items():
        if field not in allowed_fields:
            raise FilterError(f"Filtering by '{field}' is not allowed. Allowed fields: {sorted(allowed_fields)}")
        must.append(_condition(field, allowed_fields[field], value))
    return models.Filter(must=must)


@dataclass
class SearchHit:
    product_id: str
    score: float
    metadata: dict

    def as_dict(self) -> dict:
        return {"product_id": self.product_id, "score": round(self.score, 6), "metadata": self.metadata}


def collapse_duplicates(ranked: list[tuple[SearchHit, object]], threshold: float) -> list[tuple[SearchHit, object]]:
    """Drops products whose best image vector is a near-copy (cosine >= threshold) of the best image
    of a product ranked above it, e.g. the same photo listed under two product ids."""
    kept: list[tuple[SearchHit, object]] = []
    kept_vecs: list[np.ndarray] = []
    for hit, vec in ranked:
        if vec is not None:
            v = np.asarray(vec, dtype=np.float32)
            if kept_vecs and float(np.max(np.stack(kept_vecs) @ v)) >= threshold:
                continue
            kept_vecs.append(v)
        kept.append((hit, vec))
    return kept


class Searcher:
    def __init__(self, client: QdrantClient, settings: Settings):
        self.client = client
        self.settings = settings
        self.collection = settings.qdrant.collection

    def _fetch(self, query: list[float], limit: int, flt: models.Filter | None, with_vectors: bool = False):
        ef = self.settings.qdrant.hnsw.search_ef
        try:
            return self.client.query_points(
                self.collection,
                query=query,
                limit=limit,
                query_filter=flt,
                search_params=models.SearchParams(hnsw_ef=max(ef, limit)) if ef else None,
                with_payload=True,
                with_vectors=with_vectors,
            ).points
        except (ResponseHandlingException, UnexpectedResponse, ConnectionError, OSError) as e:
            raise SearchUnavailableError(f"Qdrant unavailable: {e}") from e

    def _rank(self, points, query_category: str | None) -> list[tuple[SearchHit, object]]:
        """Groups points by product (best image) and applies the category bonus; sorted by final score."""
        cfg = self.settings.retrieval
        boost = bool(query_category) and (cfg.category_boost > 0 or cfg.group_boost > 0)
        query_group = category_group(query_category) if boost else None
        best: dict[str, tuple[SearchHit, object]] = {}
        for p in points:  # sorted by similarity, descending
            payload = p.payload or {}
            pid = str(payload.get("product_id", p.id))
            if pid in best:
                continue
            score = float(p.score)
            if boost:
                cat = payload.get(cfg.catalog_category_field)
                if cat == query_category:
                    score += cfg.category_boost
                if query_group and category_group(cat) == query_group:
                    score += cfg.group_boost
            meta = {key: v for key, v in payload.items() if key not in _INTERNAL_FIELDS}
            best[pid] = (SearchHit(product_id=pid, score=score, metadata=meta), p.vector)
        # stable sort keeps the similarity order among equal final scores
        return sorted(best.values(), key=lambda hv: -hv[0].score)

    def search(
        self, vector: np.ndarray, k: int, filters: dict | None = None, query_category: str | None = None
    ) -> list[SearchHit]:
        """Top-k distinct products among products matching `filters`.

        Points (images) are fetched with oversampling and grouped by product here, keeping each
        product's best image. Qdrant's built-in `query_points_groups` was not used: in our tests it
        returned different orderings for the same query vector, which breaks reproducibility.

        Optional steps (`retrieval` settings): category bonus for results whose predicted category
        matches `query_category` (re-ranking of a candidate pool) and alpha query expansion.
        """
        cfg = self.settings.retrieval
        flt = build_filter(filters, self.settings.search.filter_fields)
        query = np.asarray(vector, dtype=np.float32)
        rerank = bool(query_category) and (cfg.category_boost > 0 or cfg.group_boost > 0)
        limit = k * self.settings.search.oversampling
        if rerank or cfg.query_expansion_top_n:
            limit = max(limit, cfg.rerank_pool)

        if cfg.query_expansion_top_n:
            ranked = self._rank(self._fetch(query.tolist(), limit, flt, with_vectors=True), query_category)
            top = [(hit, vec) for hit, vec in ranked[: cfg.query_expansion_top_n] if vec is not None]
            if top:
                expanded = query.copy()
                for hit, vec in top:
                    sim = float(np.dot(query, vec))  # similarity without the category bonus
                    expanded += max(sim, 0.0) ** cfg.query_expansion_alpha * np.asarray(vec, dtype=np.float32)
                query = expanded / max(float(np.linalg.norm(expanded)), 1e-12)

        collapse = self.settings.search.collapse_duplicates
        while True:
            points = self._fetch(query.tolist(), limit, flt, with_vectors=collapse is not None)
            ranked = self._rank(points, query_category)
            if collapse is not None:
                ranked = collapse_duplicates(ranked, collapse)
            # Enough distinct products, or the (filtered) collection is exhausted.
            if len(ranked) >= k or len(points) < limit:
                return [hit for hit, _ in ranked[:k]]
            limit *= 2

    def is_available(self) -> bool:
        try:
            return self.client.collection_exists(self.collection)
        except Exception:  # noqa: BLE001
            return False
