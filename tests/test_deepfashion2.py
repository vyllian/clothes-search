"""DeepFashion2 import on a tiny synthetic split with the official annotation format."""

import json

from PIL import Image

from core import deepfashion2, lookbench
from core.config import Settings


def _write(split_dir, name, anno):
    Image.new("RGB", (64, 64), (200, 30, 30)).save(split_dir / "image" / f"{name}.jpg")
    (split_dir / "annos" / f"{name}.json").write_text(json.dumps(anno), encoding="utf-8")


def _item(category, style, box=(1, 2, 30, 40)):
    return {"category_name": category, "category_id": 1, "style": style, "bounding_box": list(box)}


def test_prepare_builds_catalog_and_queries(tmp_path):
    settings = Settings(catalog={"data_dir": str(tmp_path)})
    split = tmp_path / "raw" / "validation"
    (split / "image").mkdir(parents=True)
    (split / "annos").mkdir(parents=True)
    # pair 1: two shop photos of style 1 (+ an unmatched trousers item), one consumer photo
    _write(split, "000001", {"source": "shop", "pair_id": 1, "item1": _item("long sleeve outwear", 1),
                             "item2": _item("trousers", 0)})
    _write(split, "000002", {"source": "shop", "pair_id": 1, "item1": _item("long sleeve outwear", 1)})
    _write(split, "000003", {"source": "user", "pair_id": 1, "item1": _item("long sleeve outwear", 1, (5, 5, 50, 60)),
                             "item2": _item("skirt", 0)})
    # pair 2: consumer photo whose shop product is missing -> no query
    _write(split, "000004", {"source": "user", "pair_id": 2, "item1": _item("skirt", 3)})

    manifest = deepfashion2.prepare("validation", settings=settings)

    products = {p.product_id: p for p in lookbench.load_products(settings=settings)}
    assert set(products) == {"df2-1-1", "df2-1-s0-000001-2"}
    jacket = products["df2-1-1"]
    assert jacket.images == ["catalog/images/000001.jpg", "catalog/images/000002.jpg"]
    assert jacket.metadata["category"] == "jacket" and jacket.metadata["matchable"] is True
    assert products["df2-1-s0-000001-2"].metadata["matchable"] is False  # style 0 -> distractor
    assert products["df2-1-s0-000001-2"].metadata["category"] == "pants"
    assert (tmp_path / "catalog" / "images" / "000002.jpg").is_file()

    queries = lookbench.load_queries(settings)
    assert len(queries) == 1
    q = queries[0]
    assert q["target_product_id"] == "df2-1-1" and q["bbox"] == [5.0, 5.0, 50.0, 60.0]
    assert q["category"] == "jacket" and (tmp_path / q["image"]).is_file()

    assert manifest["catalog_products"] == 2 and manifest["catalog_products_labeled"] == 1
    assert manifest["queries"] == 1 and manifest["source"]["dataset"] == "DeepFashion2"


def test_prepare_requires_unpacked_split(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        deepfashion2.prepare("validation", settings=Settings(catalog={"data_dir": str(tmp_path)}))
