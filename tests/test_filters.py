import pytest
from qdrant_client import models

from core.search import FilterError, build_filter

FIELDS = {"category": "keyword", "color": "keyword", "brand": "keyword", "price": "float", "size": "integer", "synthetic": "bool"}


def conds(flt):
    return {c.key: c for c in flt.must}


def test_empty_filter_means_whole_catalog():
    assert build_filter(None, FIELDS) is None
    assert build_filter({}, FIELDS) is None


def test_example_from_spec():
    flt = build_filter({"category": "dress", "color": ["black", "red"], "price": {"lte": 100}}, FIELDS)
    c = conds(flt)
    assert c["category"].match == models.MatchValue(value="dress")
    assert c["color"].match == models.MatchAny(any=["black", "red"])
    assert c["price"].range == models.Range(lte=100.0)


def test_scalar_float_becomes_exact_range():
    c = conds(build_filter({"price": 49.99}, FIELDS))
    assert c["price"].range == models.Range(gte=49.99, lte=49.99)


def test_bool_and_integer_fields():
    c = conds(build_filter({"synthetic": False, "size": [38, 40]}, FIELDS))
    assert c["synthetic"].match == models.MatchValue(value=False)
    assert c["size"].match == models.MatchAny(any=[38, 40])


@pytest.mark.parametrize(
    "filters, message",
    [
        ({"material": "silk"}, "not allowed"),
        ({"category": 5}, "Invalid value"),
        ({"category": {"lte": 3}}, "only allowed for numeric"),
        ({"price": {"max": 3}}, "must use keys"),
        ({"price": {}}, "must use keys"),
        ({"price": {"lte": "cheap"}}, "Invalid value"),
        ({"price": [1.0, 2.0]}, "only allowed for keyword"),
        ({"color": []}, "Empty list"),
        ({"color": ["black", 1]}, "Invalid value"),
        ({"synthetic": "yes"}, "Invalid value"),
        ({"size": True}, "Invalid value"),
        (["category"], "JSON object"),
    ],
)
def test_invalid_filters_rejected(filters, message):
    with pytest.raises(FilterError, match=message):
        build_filter(filters, FIELDS)
