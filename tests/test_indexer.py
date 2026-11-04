"""Indexer tests against Qdrant local (in-memory) mode."""

import numpy as np
import pytest
from qdrant_client import QdrantClient

from core.config import Settings
from core.indexer import CollectionMismatchError, Indexer, IndexItem, point_id


@pytest.fixture
def indexer():
    settings = Settings(qdrant={"collection": "test_products"})
    idx = Indexer(QdrantClient(":memory:"), settings)
    idx.ensure_collection(dim=8)
    return idx


def vec(seed):
    v = np.random.default_rng(seed).normal(size=8)
    return v / np.linalg.norm(v)


def test_point_id_deterministic():
    assert point_id("a", 0) == point_id("a", 0)
    assert point_id("a", 0) != point_id("a", 1)


def test_upsert_is_idempotent(indexer):
    items = [IndexItem("p1", 0, vec(1), {"category": "coat"}), IndexItem("p1", 1, vec(2), {"category": "coat"})]
    indexer.upsert(items)
    indexer.upsert(items)
    assert indexer.count() == 2
    assert indexer.product_exists("p1")
    assert indexer.get_product_payload("p1")["category"] == "coat"


def test_delete_product_removes_all_images(indexer):
    indexer.upsert([IndexItem("p1", 0, vec(1), {}), IndexItem("p1", 1, vec(2), {}), IndexItem("p2", 0, vec(3), {})])
    assert indexer.delete_product("p1") == 2
    assert not indexer.product_exists("p1")
    assert indexer.count() == 1
    assert indexer.delete_product("missing") == 0


def test_update_payload(indexer):
    indexer.upsert([IndexItem("p1", 0, vec(1), {"price": 10.0})])
    indexer.update_payload("p1", {"price": 20.0})
    assert indexer.get_product_payload("p1")["price"] == 20.0


def test_existing_point_ids(indexer):
    indexer.upsert([IndexItem("p1", 0, vec(1), {})])
    assert indexer.existing_point_ids([point_id("p1", 0), point_id("p9", 0)]) == {point_id("p1", 0)}


def test_dimension_mismatch_detected(indexer):
    with pytest.raises(CollectionMismatchError):
        indexer.ensure_collection(dim=16)
    indexer.ensure_collection(dim=16, recreate=True)
    assert indexer.count() == 0
