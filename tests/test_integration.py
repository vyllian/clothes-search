"""Integration test "indexing -> search" with real models and a running Qdrant.

Run: uv run pytest -m integration   (needs `docker compose up -d qdrant`, detector weights,
the embedding model in the HF cache and prepared LookBench data).
"""

from __future__ import annotations

import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core.config import Settings
from core.lookbench import data_dir, products_file

pytestmark = pytest.mark.integration

COLLECTION = "integration_test"
KEY = {"X-API-Key": "integration-key"}


@pytest.fixture(scope="module")
def settings():
    s = Settings(qdrant={"collection": COLLECTION}, api={"api_key": KEY["X-API-Key"]})
    if not products_file(s).is_file():
        pytest.skip("LookBench data not prepared (scripts.import_catalog prepare)")
    if not s.resolve_path(s.detector.weights_path).is_file():
        pytest.skip("detector weights missing")
    return s


@pytest.fixture(scope="module")
def client(settings):
    from qdrant_client import QdrantClient

    qc = QdrantClient(url=settings.qdrant.url, timeout=5)
    try:
        qc.get_collections()
    except Exception:  # noqa: BLE001
        pytest.skip("Qdrant is not running")
    if qc.collection_exists(COLLECTION):
        qc.delete_collection(COLLECTION)

    from api.main import create_app

    with TestClient(create_app(settings=settings)) as c:  # lifespan loads real models
        yield c
    qc.delete_collection(COLLECTION)


def _products(settings, n=4):
    rows = [json.loads(line) for line in products_file(settings).open(encoding="utf-8")]
    labeled = [r for r in rows if r["metadata"].get("category")]
    return labeled[:n]


def _jpeg(path) -> bytes:
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def test_index_then_search_finds_same_product(client, settings):
    root = data_dir(settings)
    products = _products(settings)
    for p in products:
        meta = {k: v for k, v in p["metadata"].items() if k in ("category", "material", "style")}
        r = client.post(
            "/products",
            headers=KEY,
            data={"product_id": p["product_id"], "metadata": json.dumps(meta)},
            files=[("images", (f"{i}.jpg", _jpeg(root / ref), "image/jpeg")) for i, ref in enumerate(p["images"])],
        )
        assert r.status_code == 201, r.text

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["components"]["qdrant"]["points"] == sum(len(p["images"]) for p in products)

    for p in products:
        img = _jpeg(root / p["images"][0])
        r = client.post("/search", files={"file": ("q.jpg", img, "image/jpeg")}, data={"k": "3"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["results"][0]["product_id"] == p["product_id"]
        # < 1.0: the catalog vector is built with the known category (item cut-out), the query picks automatically
        assert body["results"][0]["score"] > 0.8
        assert body["processing_time_ms"] < 2000

    # two-step flow on the same photo + category filter
    p = products[0]
    det = client.post("/detect", files={"file": ("q.jpg", _jpeg(root / p["images"][0]), "image/jpeg")}).json()
    data = {"image_id": det["image_id"], "item_id": "full", "filters": json.dumps({"category": p["metadata"]["category"]})}
    r = client.post("/search", data=data)
    assert r.status_code == 200
    assert all(x["metadata"]["category"] == p["metadata"]["category"] for x in r.json()["results"])

    # removal takes effect immediately, without restarting the service
    assert client.delete(f"/products/{p['product_id']}", headers=KEY).status_code == 200
    r = client.post("/search", files={"file": ("q.jpg", _jpeg(root / p["images"][0]), "image/jpeg")}).json()
    assert p["product_id"] not in [x["product_id"] for x in r["results"]]
