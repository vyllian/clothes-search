"""Retrieval quality metrics and statistics used by scripts/evaluate.py and scripts/benchmark.py.

Conventions: ranks are 1-based; `None` means the target was not retrieved within the cut-off.
Each LookBench query has exactly one target product, so Recall@K is the hit rate at K and
AP@K = 1/rank (mAP@K = MRR@K). Graded relevance for NDCG: 2 = target product,
1 = another product of the same category, 0 = otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def rank_of(target: str, ranked_ids: Sequence[str]) -> int | None:
    for i, pid in enumerate(ranked_ids, start=1):
        if pid == target:
            return i
    return None


def recall_at_k(rank: int | None, k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def precision_at_k(relevant: Sequence[bool], k: int) -> float:
    """Fraction of the first k results that are relevant (missing results count as non-relevant)."""
    return sum(bool(r) for r in relevant[:k]) / k


def average_precision_at_k(relevant: Sequence[bool], k: int, n_relevant: int) -> float:
    """AP@k = (1 / min(n_relevant, k)) * sum_{i<=k, rel_i} precision@i."""
    if n_relevant <= 0:
        return 0.0
    hits, total = 0, 0.0
    for i, rel in enumerate(relevant[:k], start=1):
        if rel:
            hits += 1
            total += hits / i
    return total / min(n_relevant, k)


def dcg(gains: Sequence[float]) -> float:
    return sum((2.0**g - 1.0) / math.log2(i + 1) for i, g in enumerate(gains, start=1))


def ndcg_at_k(gains: Sequence[float], ideal_gains: Sequence[float], k: int) -> float:
    ideal = dcg(sorted(ideal_gains, reverse=True)[:k])
    return dcg(list(gains)[:k]) / ideal if ideal > 0 else 0.0


def graded_gains(ranked_ids: Sequence[str], ranked_categories: Sequence[str | None], target: str, category: str | None) -> list[float]:
    return [
        2.0 if pid == target else (1.0 if category and cat == category else 0.0)
        for pid, cat in zip(ranked_ids, ranked_categories)
    ]


def ideal_graded_gains(n_same_category: int, k: int) -> list[float]:
    """Best possible ranking: the target, then other products of the same category."""
    return [2.0] + [1.0] * max(0, min(k - 1, n_same_category - 1))


def bootstrap_ci(values: Sequence[float], n_resamples: int = 1000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and percentile bootstrap (1 - alpha) confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(arr.mean()), float(lo), float(hi)


def latency_stats(values_ms: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values_ms, dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0}
    return {
        "n": int(len(arr)),
        "median_ms": round(float(np.median(arr)), 1),
        "mean_ms": round(float(arr.mean()), 1),
        "p95_ms": round(float(np.quantile(arr, 0.95)), 1),
        "max_ms": round(float(arr.max()), 1),
    }
