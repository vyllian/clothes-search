import pytest
from PIL import Image

from core.catalog import estimate_color, pick_vocab, split_attributes, synthetic_fields, MATERIALS
from core.categories import category_group, normalize_category


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("trench coat", "coat"),
        ("denim shorts", "shorts"),
        ("sock boot", "shoes"),
        ("white low-top sneakers", "shoes"),
        ("KATE FAUX LEATHER SHORTS - BLACK", "shorts"),
        ("YSL Crossbody Bag", "bag"),
        ("hoodie", "sweatshirt"),
        ("white t-shirt", "t-shirt"),
        ("jeans", "pants"),
        ("product label", "other"),
        (None, "other"),
        # detector vocabularies
        ("long_sleeved_outwear", "jacket"),
        ("vest_dress", "dress"),
        ("top, t-shirt, sweatshirt", "t-shirt"),
        ("shirt, blouse", "shirt"),
    ],
)
def test_normalize_category(raw, expected):
    assert normalize_category(raw) == expected


def test_category_groups():
    assert category_group("coat") == category_group("jacket") == "upper"
    assert category_group("skirt") == "lower"
    assert category_group("shoes") == "feet"
    assert category_group("other") is None


def test_split_attributes_and_vocab():
    attrs = split_attributes("long_sleeve", "leather, suede, false")
    assert attrs == ["long sleeve", "leather", "suede"]
    assert pick_vocab(attrs, MATERIALS) == "leather"


@pytest.mark.parametrize(
    "rgb, expected",
    [((10, 10, 10), "black"), ((250, 250, 250), "white"), ((128, 128, 128), "gray"),
     ((200, 20, 20), "red"), ((20, 40, 180), "blue"), ((30, 150, 40), "green"), ((110, 60, 30), "brown")],
)
def test_estimate_color_solid(rgb, expected):
    assert estimate_color(Image.new("RGB", (32, 32), rgb), background_color=None) == expected


def test_estimate_color_ignores_fill_background():
    img = Image.new("RGB", (40, 40), (255, 255, 255))
    img.paste((200, 20, 20), (10, 10, 30, 30))  # 25% red item on white fill
    assert estimate_color(img, background_color=(255, 255, 255)) == "red"


def test_synthetic_fields_deterministic_and_marked():
    a = synthetic_fields("p-1", "coat", seed=42)
    assert a == synthetic_fields("p-1", "coat", seed=42)
    assert a != synthetic_fields("p-2", "coat", seed=42) or a["price"] != synthetic_fields("p-1", "coat", 7)["price"]
    assert a["synthetic"] is True
    assert a["synthetic_fields"] == ["brand", "price"]
    assert a["price"] > 0
