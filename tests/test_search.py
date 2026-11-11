"""Search module tests against Qdrant local (in-memory) mode."""

import numpy as np
import pytest
from qdrant_client import QdrantClient

from core.config import Settings
from core.indexer import Indexer, IndexItem
from core.search import FilterError, Searcher, SearchUnavailableError


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def searcher():
    settings = Settings(qdrant={"collection": "test_search"})
    client = QdrantClient(":memory:")
    idx = Indexer(client, settings)
    idx.ensure_collection(dim=3)
    idx.upsert([
        IndexItem("coat-black", 0, unit([1, 0, 0]), {"category": "coat", "color": "black", "price": 150.0}),
        IndexItem("coat-black", 1, unit([0.9, 0.1, 0]), {"category": "coat", "color": "black", "price": 150.0}),
        IndexItem("coat-red", 0, unit([0.8, 0.2, 0]), {"category": "coat", "color": "red", "price": 90.0}),
        IndexItem("dress-red", 0, unit([0.5, 0.5, 0]), {"category": "dress", "color": "red", "price": 60.0}),
        IndexItem("shoes", 0, unit([0, 0, 1]), {"category": "shoes", "color": "white", "price": 80.0}),
    ])
    return Searcher(client, settings)


def test_results_are_distinct_products_sorted_by_score(searcher):
    hits = searcher.search(unit([1, 0, 0]), k=3)
    assert [h.product_id for h in hits] == ["coat-black", "coat-red", "dress-red"]
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert "product_id" not in hits[0].metadata and hits[0].metadata["category"] == "coat"


def test_filter_restricts_search_space(searcher):
    hits = searcher.search(unit([1, 0, 0]), k=5, filters={"color": "red"})
    assert {h.product_id for h in hits} == {"coat-red", "dress-red"}


def test_filter_applied_during_search_not_after(searcher):
    # The only shoe is the least similar item; post-filtering a top-1 would return nothing.
    hits = searcher.search(unit([1, 0, 0]), k=1, filters={"category": "shoes"})
    assert [h.product_id for h in hits] == ["shoes"]


def test_range_and_any_filters(searcher):
    hits = searcher.search(unit([1, 0, 0]), k=5, filters={"category": ["coat", "dress"], "price": {"lte": 100}})
    assert {h.product_id for h in hits} == {"coat-red", "dress-red"}


def test_no_matches_returns_empty(searcher):
    assert searcher.search(unit([1, 0, 0]), k=5, filters={"color": "purple"}) == []


def test_invalid_filter_raises(searcher):
    with pytest.raises(FilterError):
        searcher.search(unit([1, 0, 0]), k=5, filters={"unknown": 1})


def test_unreachable_qdrant_raises_unavailable():
    settings = Settings(qdrant={"url": "http://127.0.0.1:1", "timeout_s": 1})
    s = Searcher(QdrantClient(url=settings.qdrant.url, timeout=1), settings)
    with pytest.raises(SearchUnavailableError):
        s.search(unit([1, 0, 0]), k=1)
    assert s.is_available() is False


def test_product_with_many_images_does_not_crowd_out_others():
    settings = Settings(qdrant={"collection": "test_crowd"}, search={"oversampling": 1})
    client = QdrantClient(":memory:")
    idx = Indexer(client, settings)
    idx.ensure_collection(dim=3)
    # 12 near-identical images of one product rank above everything else
    idx.upsert([IndexItem("many", i, unit([1, 0.001 * i, 0]), {}) for i in range(12)])
    idx.upsert([IndexItem(f"other-{i}", 0, unit([0.5, 0.5, 0.1 * i]), {}) for i in range(3)])
    hits = Searcher(client, settings).search(unit([1, 0, 0]), k=3)
    assert [h.product_id for h in hits][0] == "many"
    assert len({h.product_id for h in hits}) == 3


def test_search_is_deterministic(searcher):
    q = unit([0.7, 0.3, 0.1])
    first = [(h.product_id, h.score) for h in searcher.search(q, k=4)]
    assert all([(h.product_id, h.score) for h in searcher.search(q, k=4)] == first for _ in range(5))
