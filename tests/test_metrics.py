import math

import pytest

from core.metrics import (
    average_precision_at_k,
    bootstrap_ci,
    graded_gains,
    ideal_graded_gains,
    latency_stats,
    ndcg_at_k,
    precision_at_k,
    rank_of,
    recall_at_k,
)


def test_rank_and_recall():
    ids = ["a", "b", "c"]
    assert rank_of("b", ids) == 2
    assert rank_of("z", ids) is None
    assert recall_at_k(2, 1) == 0.0
    assert recall_at_k(2, 5) == 1.0
    assert recall_at_k(None, 10) == 0.0


def test_precision_counts_missing_results_as_irrelevant():
    assert precision_at_k([True, False], 5) == pytest.approx(0.2)
    assert precision_at_k([True, True, False, True, False], 5) == pytest.approx(0.6)


def test_average_precision_single_relevant_equals_reciprocal_rank():
    assert average_precision_at_k([False, False, True], 10, n_relevant=1) == pytest.approx(1 / 3)
    assert average_precision_at_k([False] * 10, 10, n_relevant=1) == 0.0


def test_average_precision_multiple_relevant():
    # relevant at 1 and 3, two relevant in total: (1/1 + 2/3) / 2
    assert average_precision_at_k([True, False, True], 10, n_relevant=2) == pytest.approx((1 + 2 / 3) / 2)


def test_ndcg_perfect_and_partial():
    ideal = ideal_graded_gains(n_same_category=3, k=5)
    assert ideal == [2.0, 1.0, 1.0]
    assert ndcg_at_k([2.0, 1.0, 1.0, 0.0, 0.0], ideal, 5) == pytest.approx(1.0)
    # target at rank 2 behind a same-category product
    gains = [1.0, 2.0, 1.0]
    expected = (1 / math.log2(2) + 3 / math.log2(3) + 1 / math.log2(4)) / (3 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4))
    assert ndcg_at_k(gains, ideal, 5) == pytest.approx(expected)
    assert ndcg_at_k([0.0, 0.0], ideal, 5) == 0.0


def test_graded_gains():
    gains = graded_gains(["t", "x", "y"], ["coat", "coat", None], target="t", category="coat")
    assert gains == [2.0, 1.0, 0.0]


def test_bootstrap_ci_contains_mean_and_is_reproducible():
    values = [1.0] * 40 + [0.0] * 60
    mean, lo, hi = bootstrap_ci(values, n_resamples=1000, seed=1)
    assert mean == pytest.approx(0.4)
    assert lo < 0.4 < hi
    assert 0.25 < lo and hi < 0.55
    assert bootstrap_ci(values, seed=1) == (mean, lo, hi)


def test_latency_stats():
    s = latency_stats([100, 200, 300, 400, 1000])
    assert s["median_ms"] == 300 and s["mean_ms"] == 400 and s["max_ms"] == 1000
    assert latency_stats([]) == {"n": 0}
