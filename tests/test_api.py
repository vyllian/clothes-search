"""API tests with fake models and in-memory Qdrant."""

from __future__ import annotations

import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from qdrant_client import QdrantClient

from api.main import create_app
from api.services import build_services
from core.config import Settings
from core.pipeline import VisionPipeline
from core.search import SearchUnavailableError
from tests.fakes import ColorEmbedder, HalvesDetector, two_tone

KEY = {"X-API-Key": "secret"}
RED, BLUE, GREEN, YELLOW = (200, 20, 20), (20, 20, 200), (20, 160, 20), (220, 200, 20)


def jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def make_client(tmp_path):
    def _make(api_key="secret", detector=True, **overrides):
        settings = Settings(
            api={"api_key": api_key, "max_file_size_mb": 0.05},
            catalog={"data_dir": str(tmp_path)},
            qdrant={"collection": "api_test"},
            detector={"crop_padding": 0.0, "pad_to_square": False},
            **overrides,
        )
        pipeline = VisionPipeline(ColorEmbedder(), HalvesDetector(detector), settings)
        services = build_services(settings, pipeline=pipeline, client=QdrantClient(":memory:"))
        return TestClient(create_app(services=services))

    return _make


@pytest.fixture
def client(make_client):
    return make_client()


def add(client, image: Image.Image, metadata: dict, product_id: str | None = None):
    data = {"metadata": json.dumps(metadata)}
    if product_id:
        data["product_id"] = product_id
    return client.post("/products", headers=KEY, files=[("images", ("p.jpg", jpeg(image), "image/jpeg"))], data=data)


@pytest.fixture
def catalog(client):
    # Products photographed as a single solid-colored item (detector finds coat+trousers of the same color).
    for pid, color, cat, price in [("red-coat", RED, "coat", 120.0), ("blue-coat", BLUE, "coat", 80.0),
                                   ("green-pants", GREEN, "pants", 50.0), ("yellow-pants", YELLOW, "pants", 40.0)]:
        r = add(client, Image.new("RGB", (60, 80), color), {"category": cat, "price": price, "brand": "B"}, pid)
        assert r.status_code == 201, r.text
    return client


# --- search ------------------------------------------------------------------------------------


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["components"]["models"]["dim"] == 4


def test_one_step_search_uses_most_confident_in_scope_item(catalog):
    # red top (coat, conf 0.9) + green bottom (trousers, 0.7); the bag (0.95) is out of scope.
    r = catalog.post("/search", files={"file": ("q.jpg", jpeg(two_tone(RED, GREEN)), "image/jpeg")}, data={"k": "2"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["results"][0]["product_id"] == "red-coat"
    assert len(body["results"]) == 2
    assert body["detection"]["found"] is True
    assert body["detection"]["used_class"] == "long_sleeved_outwear"
    assert len(body["detection"]["boxes"]) == 2  # bag dropped
    assert body["processing_time_ms"] > 0
    assert {"detection", "embedding", "search"} <= body["timings_ms"].keys()
    scores = [x["score"] for x in body["results"]]
    assert scores == sorted(scores, reverse=True)


def test_two_step_search_with_selected_item(catalog):
    r = catalog.post("/detect", files={"file": ("q.png", png(two_tone(RED, GREEN)), "image/png")})
    assert r.status_code == 200, r.text
    det = r.json()
    assert [i["category"] for i in det["items"]] == ["jacket", "pants"]
    assert det["items"][0]["thumbnail"].startswith("data:image/jpeg;base64,")
    assert det["default_item_id"] == 0

    pants = next(i["item_id"] for i in det["items"] if i["category"] == "pants")
    detector_calls = catalog.app.state.services.pipeline.detector.calls
    r = catalog.post("/search", data={"image_id": det["image_id"], "item_id": str(pants), "k": "1"})
    assert r.status_code == 200, r.text
    assert r.json()["results"][0]["product_id"] == "green-pants"
    assert catalog.app.state.services.pipeline.detector.calls == detector_calls  # no second detection


def test_two_step_search_full_photo(catalog):
    det = catalog.post("/detect", files={"file": ("q.jpg", jpeg(two_tone(RED, GREEN)), "image/jpeg")}).json()
    r = catalog.post("/search", data={"image_id": det["image_id"], "item_id": "full"})
    assert r.status_code == 200
    assert r.json()["detection"]["used_box"] is None


def test_detect_with_nothing_found(make_client):
    client = make_client(detector=False)
    det = client.post("/detect", files={"file": ("q.jpg", jpeg(Image.new("RGB", (40, 40), RED)), "image/jpeg")}).json()
    assert det["items"] == [] and det["default_item_id"] is None
    r = client.post("/search", data={"image_id": det["image_id"]})
    assert r.status_code == 200
    assert r.json()["detection"]["found"] is False


def test_filters_restrict_results(catalog):
    q = {"file": ("q.jpg", jpeg(two_tone(RED, GREEN)), "image/jpeg")}
    r = catalog.post("/search", files=q, data={"filters": json.dumps({"category": "pants", "price": {"lte": 45}})})
    assert r.status_code == 200, r.text
    assert [x["product_id"] for x in r.json()["results"]] == ["yellow-pants"]


# --- validation errors -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "files, data, error",
    [
        (None, {}, "invalid_request"),  # neither file nor image_id
        ({"file": ("q.gif", b"GIF89a....", "image/gif")}, {}, "invalid_image"),
        ({"file": ("q.jpg", b"\xff\xd8\xff" + b"0" * 50, "image/jpeg")}, {}, "invalid_image"),
        ({"file": ("q.jpg", b"\xff\xd8\xff" + b"0" * 60_000, "image/jpeg")}, {}, "invalid_image"),  # > 0.05 MB
        ("ok", {"k": "0"}, "invalid_request"),
        ("ok", {"k": "1000"}, "invalid_request"),
        ("ok", {"k": "abc"}, "invalid_request"),
        ("ok", {"filters": "{not json"}, "invalid_request"),
        ("ok", {"filters": json.dumps({"attributes": "silk"})}, "invalid_filters"),
        ("ok", {"filters": json.dumps({"price": {"lte": "cheap"}})}, "invalid_filters"),
        ("ok", {"box": "[1,2,3]"}, "invalid_request"),
        ("ok", {"item_id": "0"}, "invalid_request"),  # item_id without image_id
    ],
)
def test_search_validation_errors(client, files, data, error):
    if files == "ok":
        files = {"file": ("q.jpg", jpeg(Image.new("RGB", (20, 20), RED)), "image/jpeg")}
    r = client.post("/search", files=files, data=data)
    assert r.status_code == 400, r.text
    assert r.json()["error"] == error
    assert r.json()["detail"]


def test_unknown_image_id_is_404(client):
    r = client.post("/search", data={"image_id": "nope"})
    assert r.status_code == 404
    assert r.json()["error"] == "image_not_found"


def test_item_id_out_of_range(client):
    det = client.post("/detect", files={"file": ("q.jpg", jpeg(two_tone(RED, GREEN)), "image/jpeg")}).json()
    r = client.post("/search", data={"image_id": det["image_id"], "item_id": "7"})
    assert r.status_code == 400


def test_qdrant_unavailable_is_503(client, monkeypatch):
    def boom(*a, **kw):
        raise SearchUnavailableError("Qdrant unavailable: connection refused")

    monkeypatch.setattr(client.app.state.services.searcher, "search", boom)
    r = client.post("/search", files={"file": ("q.jpg", jpeg(Image.new("RGB", (20, 20), RED)), "image/jpeg")})
    assert r.status_code == 503
    assert r.json()["error"] == "vector_db_unavailable"


def test_health_degraded_when_qdrant_down(client, monkeypatch):
    def boom():
        raise ConnectionError("refused")

    monkeypatch.setattr(client.app.state.services.indexer, "collection_exists", boom)
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["components"]["qdrant"]["status"] == "unavailable"


# --- admin / security --------------------------------------------------------------------------


def test_admin_requires_api_key(client):
    files = [("images", ("p.jpg", jpeg(Image.new("RGB", (20, 20), RED)), "image/jpeg"))]
    assert client.post("/products", files=files).json()["error"] == "missing_api_key"
    r = client.post("/products", files=files, headers={"X-API-Key": "wrong"})
    assert r.status_code == 401 and r.json()["error"] == "invalid_api_key"
    assert client.delete("/products/x").status_code == 401
    assert client.post("/catalog/import", json={}).status_code == 401


def test_admin_disabled_without_configured_key(make_client):
    client = make_client(api_key="")
    r = client.delete("/products/x", headers=KEY)
    assert r.status_code == 401 and r.json()["error"] == "admin_disabled"


def test_product_lifecycle(client):
    r = add(client, Image.new("RGB", (60, 80), BLUE), {"category": "coat", "price": 99.5, "brand": "Acme"})
    assert r.status_code == 201
    pid = r.json()["product_id"]
    assert r.json()["indexed_images"] == 1

    assert add(client, Image.new("RGB", (60, 80), BLUE), {}, pid).status_code == 409

    hit = client.post("/search", files={"file": ("q.jpg", jpeg(Image.new("RGB", (60, 80), BLUE)), "image/jpeg")}).json()["results"][0]
    assert hit["product_id"] == pid
    assert hit["metadata"]["brand"] == "Acme" and hit["metadata"]["color"] == "blue"
    assert "synthetic" not in hit["metadata"]  # real data is never padded with synthetic fields
    assert client.get("/images/" + hit["metadata"]["image_url"]).status_code == 200

    # metadata-only update; null removes a field
    r = client.put(f"/products/{pid}", headers=KEY, data={"metadata": json.dumps({"price": 79.0, "brand": None})})
    assert r.status_code == 200 and r.json()["status"] == "updated"
    meta = client.app.state.services.indexer.get_product_payload(pid)
    assert meta["price"] == 79.0 and "brand" not in meta

    # image update: re-embedded, color re-estimated, other metadata kept
    r = client.put(f"/products/{pid}", headers=KEY, files=[("images", ("p.jpg", jpeg(Image.new("RGB", (60, 80), RED)), "image/jpeg"))])
    assert r.status_code == 200 and r.json()["indexed_images"] == 1
    meta = client.app.state.services.indexer.get_product_payload(pid)
    assert meta["color"] == "red" and meta["price"] == 79.0 and meta["category"] == "coat"

    r = client.delete(f"/products/{pid}", headers=KEY)
    assert r.status_code == 200 and r.json()["deleted_images"] == 1
    assert client.delete(f"/products/{pid}", headers=KEY).status_code == 404
    assert client.put(f"/products/{pid}", headers=KEY, data={"metadata": "{\"price\": 1}"}).status_code == 404


def test_add_product_validation(client):
    img = [("images", ("p.jpg", jpeg(Image.new("RGB", (20, 20), RED)), "image/jpeg"))]
    r = client.post("/products", headers=KEY, files=img, data={"metadata": json.dumps({"price": "free"})})
    assert r.status_code == 400 and r.json()["error"] == "invalid_metadata"
    r = client.post("/products", headers=KEY, files=img, data={"metadata": json.dumps({"product_id": "x"})})
    assert r.status_code == 400
    r = client.post("/products", headers=KEY, data={"metadata": "{}"})
    assert r.status_code == 400  # no images
    r = client.put("/products/x", headers=KEY)
    assert r.status_code == 400


def test_images_endpoint_blocks_traversal(client):
    assert client.get("/images/../pyproject.toml").status_code == 404
    assert client.get("/images/catalog/images/../../manifest.json").status_code == 404


# --- filter options and web UI -------------------------------------------------------------------


def test_filter_options_list_catalog_values(catalog):
    r = catalog.get("/filters")
    assert r.status_code == 200, r.text
    body = r.json()
    assert sorted(body["values"]["category"]) == ["coat", "pants"]
    assert body["values"]["brand"] == ["B"]
    assert body["ranges"]["price"] == [40.0, 120.0]
    assert "synthetic" not in body["values"]
    assert body["finetuned_weights"] is None


def test_filter_options_of_empty_catalog(client):
    r = client.get("/filters")
    assert r.status_code == 200
    assert all(v == [] for v in r.json()["values"].values()) and r.json()["ranges"] == {}


def test_web_ui_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "Пошук одягу" in page.text
    assert page.headers["cache-control"] == "no-cache"
    assert client.get("/assets/app.js").status_code == 200
    assert client.get("/assets/style.css").status_code == 200
    r = client.get("/ui/", follow_redirects=False)  # old address
    assert r.status_code in (302, 307) and r.headers["location"] == "/"


def test_web_ui_is_not_cached(client):
    assert client.get("/assets/app.js").headers["cache-control"] == "no-cache"
