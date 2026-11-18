"""Shop catalog (H&M + Myntra) conversion and the file exporter used for GPU indexing."""

import json

import numpy as np
import pytest
from PIL import Image
from qdrant_client import QdrantClient

from core import shops
from core.config import Settings
from core.indexer import FileIndexer, Indexer, IndexItem, iter_exported, load_exported


@pytest.mark.parametrize("name, color", [
    ("Black", "black"), ("Navy Blue", "blue"), ("Off White", "white"), ("Yellowish Brown", "brown"),
    ("Greyish Beige", "beige"), ("Light Pink", "pink"), ("Lilac Purple", "purple"), ("Khaki green", "green"),
    ("Bluish Green", "green"), ("Maroon", "red"), ("Multi", None), ("undefined", None), (None, None),
])
def test_color_from_name(name, color):
    assert shops.color_from_name(name) == color


def _img(path, size=(800, 1200), color=(200, 30, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


@pytest.fixture
def sources(tmp_path):
    hm = tmp_path / "hm"
    hm.mkdir()
    (hm / "articles.csv").write_text(
        "article_id,product_code,prod_name,product_type_name,product_group_name,colour_group_name,"
        "perceived_colour_master_name,department_name,index_group_name,detail_desc\n"
        "108775015,108775,Strap top,Vest top,Garment Upper body,Black,Black,Jersey Basic,Ladieswear,Jersey top.\n"
        "110065001,110065,OP T-shirt,Bra,Underwear,White,White,Lingerie,Ladieswear,Bra.\n"
        "111586001,111586,Shape Up,Trousers,Garment Lower body,Dark Blue,Blue,Trousers,Menswear,Slim trousers.\n"
        "999999999,999999,No image,Dress,Garment Full body,Red,Red,Dresses,Ladieswear,Missing image.\n",
        encoding="utf-8")
    _img(hm / "images" / "010" / "0108775015.jpg")
    _img(hm / "images" / "011" / "0110065001.jpg")
    _img(hm / "images" / "011" / "0111586001.jpg")

    my = tmp_path / "myntra"
    my.mkdir()
    (my / "styles.csv").write_text(
        "id,gender,masterCategory,subCategory,articleType,baseColour,season,year,usage,productDisplayName\n"
        "15970,Men,Apparel,Topwear,Shirts,Navy Blue,Fall,2011,Casual,Turtle Check Men Navy Blue Shirt\n"
        "39386,Men,Apparel,Bottomwear,Jeans,Blue,Summer,2012,Casual,Peter England Men Party Blue Jeans, slim\n"
        "59263,Women,Accessories,Watches,Watches,Silver,Winter,2016,Casual,Titan Women Silver Watch\n",
        encoding="utf-8")
    _img(my / "images" / "15970.jpg")
    _img(my / "images" / "39386.jpg")
    _img(my / "images" / "59263.jpg")
    (my / "styles").mkdir()
    (my / "styles" / "15970.json").write_text(json.dumps({"data": {
        "brandName": "Turtle", "price": 1299, "discountedPrice": 999, "landingPageUrl": "Shirts/Turtle/15970/buy",
        "productDescriptors": {"description": {"value": "<p>Navy &amp; blue check shirt</p>"}}}}), encoding="utf-8")
    return tmp_path, hm, my


def test_prepare_merges_shops(sources):
    root, hm, my = sources
    settings = Settings(catalog={"data_dir": str(root / "out")})
    manifest = shops.prepare(hm, my, max_side=256, workers=2, settings=settings)
    products = {json.loads(line)["product_id"]: json.loads(line)
                for line in (root / "out" / "catalog" / "products.jsonl").read_text(encoding="utf-8").splitlines()}
    # underwear, missing images and accessories are left out
    assert set(products) == {"hm-0108775015", "hm-0111586001", "myn-15970", "myn-39386"}
    assert manifest["by_source"] == {"hm": 2, "myntra": 2}

    top = products["hm-0108775015"]["metadata"]
    assert top["category"] == "t-shirt" and top["brand"] == "H&M" and top["color"] == "black"
    assert top["gender"] == "women" and top["title"] == "Strap top" and "price" not in top
    assert top["url"].endswith("productpage.0108775015.html")

    shirt = products["myn-15970"]["metadata"]
    assert shirt["brand"] == "Turtle" and shirt["price"] == 999.0 and shirt["currency"] == "INR"
    assert shirt["url"] == "https://www.myntra.com/Shirts/Turtle/15970/buy"
    assert shirt["description"] == "Navy & blue check shirt" and shirt["color"] == "blue"
    jeans = products["myn-39386"]["metadata"]  # no JSON: brand from the title, comma in the name kept
    assert jeans["title"] == "Peter England Men Party Blue Jeans, slim" and jeans["brand_source"] == "title"
    assert jeans["category"] == "pants" and "price" not in jeans

    img = Image.open(root / "out" / products["myn-15970"]["images"][0])
    assert max(img.size) == 256


def test_file_indexer_roundtrip(tmp_path):
    settings = Settings(qdrant={"collection": "shops_test"})
    exp = FileIndexer(tmp_path / "vec", settings)
    exp.ensure_collection(dim=3)
    v = np.array([1, 2, 2], dtype=np.float32) / 3
    exp.upsert([IndexItem("a", 0, v, {"category": "coat"}), IndexItem("b", 0, -v, {"category": "pants"})])
    exp.upsert([IndexItem("c", 0, v, {"category": "dress"})])

    again = FileIndexer(tmp_path / "vec", settings)  # resumable: knows what was written
    assert again.count() == 3
    assert len([items for items in iter_exported(tmp_path / "vec")]) == 2

    indexer = Indexer(QdrantClient(":memory:"), settings)
    assert load_exported(tmp_path / "vec", indexer) == 3
    assert indexer.count() == 3
    assert indexer.get_product_payload("b")["category"] == "pants"
