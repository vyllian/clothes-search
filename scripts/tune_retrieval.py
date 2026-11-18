"""Choice of query-side retrieval settings on the dev split + ablation on the test split.

No model is trained. The query image vectors (detector + embedding) are computed once and cached;
every configuration of the `retrieval` settings (text fusion, category boost, query expansion) is
then evaluated with the same Searcher code as the API. Settings are chosen by Recall@5 of the
two-step flow (user_choice) on the dev split only (30% of target products); the test split is
used once, for the ablation table that is reported.

Usage:
  uv run python -m scripts.tune_retrieval            # -> results/tune/{tuning.md, tuning.json}
  uv run python -m scripts.tune_retrieval --refresh  # recompute the query vector cache
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import time

import numpy as np

from core import lookbench
from core.config import PROJECT_ROOT, RetrievalSettings, get_settings
from core.indexer import create_client
from core.metrics import bootstrap_ci, rank_of, recall_at_k
from core.pipeline import VisionPipeline
from core.search import Searcher
from scripts.evaluate import K, _scaled_bbox, choose_user_item, split_queries

logger = logging.getLogger("tune_retrieval")
OUT = PROJECT_ROOT / "results" / "tune"
MODES = ("user_choice", "auto")


def build_cache(pipeline: VisionPipeline, queries: list[dict], settings) -> dict:
    """Raw image vector + used detector class per query and mode."""
    load = lookbench.image_loader(settings)
    root = lookbench.data_dir(settings)
    cache = {m: {"vectors": [], "classes": []} for m in MODES}
    start = time.perf_counter()
    for qi, q in enumerate(queries):
        image = load(q["image"])
        detections = pipeline.detect(image)
        best, _ = choose_user_item(detections, _scaled_bbox(q, image, root))
        prepared = {
            "auto": pipeline.prepare(image, detections=detections),
            "user_choice": pipeline.prepare(image, detections=detections, item_index=best)
            if best is not None else pipeline.prepare(image, detections=detections, full_image=True),
        }
        vectors = pipeline.embedder.embed([prepared[m][0] for m in MODES])
        for m, vec in zip(MODES, vectors):
            cache[m]["vectors"].append(vec)
            cache[m]["classes"].append(prepared[m][1].used_class or "")
        if (qi + 1) % 50 == 0:
            logger.info("cache: %d/%d queries (%.1f q/s)", qi + 1, len(queries), (qi + 1) / (time.perf_counter() - start))
    return cache


def load_or_build_cache(pipeline, queries, settings, refresh: bool) -> dict:
    path = OUT / f"query_cache_{settings.qdrant.collection}.npz"
    ids = [q["query_id"] for q in queries]
    if path.is_file() and not refresh:
        data = np.load(path, allow_pickle=False)
        if list(data["query_ids"]) == ids:
            return {m: {"vectors": data[f"{m}_vectors"], "classes": list(data[f"{m}_classes"])} for m in MODES}
        logger.info("Cache does not match the queries, rebuilding")
    cache = build_cache(pipeline, queries, settings)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, query_ids=np.array(ids),
             **{f"{m}_vectors": np.asarray(cache[m]["vectors"], dtype=np.float32) for m in MODES},
             **{f"{m}_classes": np.array(cache[m]["classes"]) for m in MODES})
    return {m: {"vectors": np.asarray(cache[m]["vectors"]), "classes": cache[m]["classes"]} for m in MODES}


def run_config(params: dict, pipeline, searcher, base_settings, queries, idx, cache, mode) -> list[int | None]:
    s = base_settings.model_copy(deep=True)
    s.retrieval = RetrievalSettings(**{**base_settings.retrieval.model_dump(), **params})
    pipeline.settings = searcher.settings = s
    ranks = []
    for i in idx:
        vec, cat = pipeline.query_vector(cache[mode]["vectors"][i], cache[mode]["classes"][i] or None)
        hits = searcher.search(vec, k=K, query_category=cat)
        ranks.append(rank_of(queries[i]["target_product_id"], [h.product_id for h in hits]))
    return ranks


def summary(ranks: list[int | None], seed: int) -> dict:
    r5 = [recall_at_k(r, 5) for r in ranks]
    _, lo, hi = bootstrap_ci(r5, 1000, seed)
    return {"n": len(ranks), "recall@1": float(np.mean([recall_at_k(r, 1) for r in ranks])),
            "recall@5": float(np.mean(r5)), "recall@5_ci95": [lo, hi],
            "recall@10": float(np.mean([recall_at_k(r, 10) for r in ranks]))}


OFF = {"text_fusion_weight": 0.0, "category_boost": 0.0, "group_boost": 0.0, "query_expansion_top_n": 0}


def main(argv: list[str] | None = None) -> None:
    settings = get_settings()
    logging.basicConfig(level=settings.logging.level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="recompute the query vector cache")
    parser.add_argument("--best", default=None, help="JSON of already chosen settings: skip the dev search")
    args = parser.parse_args(argv)
    seed = settings.catalog.seed

    queries = lookbench.load_queries(settings)
    dev_ids = {q["query_id"] for q in split_queries(queries, "dev", seed)}
    dev = [i for i, q in enumerate(queries) if q["query_id"] in dev_ids]
    test = [i for i, q in enumerate(queries) if q["query_id"] not in dev_ids]
    logger.info("Queries: %d dev / %d test", len(dev), len(test))

    pipeline = VisionPipeline.from_settings(settings)
    settings.search.collapse_duplicates = None  # same scoring as scripts/evaluate.py
    searcher = Searcher(create_client(settings), settings)
    cache = load_or_build_cache(pipeline, queries, settings, args.refresh)

    log: list[dict] = []

    def dev_score(params: dict) -> tuple[float, float]:
        ranks = run_config(params, pipeline, searcher, settings, queries, dev, cache, "user_choice")
        m = summary(ranks, seed)
        log.append({"params": params, **m})
        logger.info("dev %s -> R@1=%.3f R@5=%.3f", params, m["recall@1"], m["recall@5"])
        return m["recall@5"], m["recall@1"]

    # Coordinate search on dev: each step keeps the best value found so far.
    defaults = RetrievalSettings().model_dump()
    best = dict(OFF, query_category_source="detector")
    best_score = dev_score(best) if not args.best else None
    grids = [
        [{"query_category_source": src, "text_fusion_weight": w}
         for src, w in itertools.product(["detector", "zero_shot"], [0.0, 0.1, 0.2, 0.3, 0.5, 0.8])],
        [{"category_boost": c, "group_boost": g}
         for c, g in itertools.product([0.0, 0.01, 0.02, 0.05, 0.1], [0.0, 0.01, 0.02, 0.05])],
        [{"query_expansion_top_n": n, "query_expansion_alpha": a}
         for n, a in itertools.product([0, 1, 2, 3, 5], [1.0, 3.0])],
    ]
    if args.best:
        best, grids = {**best, **json.loads(args.best)}, []
    for grid in grids:
        for change in grid:
            params = {**best, **change}
            if params == best:
                continue
            score = dev_score(params)
            if score > best_score:
                best, best_score = params, score
        logger.info("best so far: %s (dev R@5=%.3f)", best, best_score[0])

    best = {**{k: defaults[k] for k in ("query_category_source", "query_expansion_alpha")}, **best}

    def component_best(active) -> dict:
        """Best dev configuration among those where the component is switched on (even if not chosen)."""
        tried = [e for e in log if active(e["params"])]
        if not tried:
            return dict(best)
        top = max(tried, key=lambda e: (e["recall@5"], e["recall@1"]))
        return {**{k: defaults[k] for k in ("query_category_source", "query_expansion_alpha")}, **top["params"]}

    fusion = component_best(lambda p: p["text_fusion_weight"] > 0)
    boost = component_best(lambda p: p["category_boost"] > 0 or p["group_boost"] > 0)
    qe = component_best(lambda p: p["query_expansion_top_n"] > 0)
    # Ablation on test (reported numbers): each component alone with its best dev value, then the chosen config.
    steps = [
        ("baseline (plain nearest neighbours)", dict(OFF)),
        ("text fusion", {**OFF, **{k: fusion[k] for k in ("query_category_source", "text_fusion_weight")}}),
        ("category boost", {**OFF, **{k: boost[k] for k in ("query_category_source", "category_boost", "group_boost")}}),
        ("query expansion", {**OFF, **{k: qe[k] for k in ("query_expansion_top_n", "query_expansion_alpha")}}),
        ("chosen on dev (all steps)", dict(best)),
    ]
    ablation = []
    for name, params in steps:
        row = {"step": name, "params": params}
        for mode in MODES:
            for split, idx in (("dev", dev), ("test", test)):
                row[f"{mode}_{split}"] = summary(run_config(params, pipeline, searcher, settings, queries, idx, cache, mode), seed)
        ablation.append(row)
        logger.info("%s: test user_choice R@5=%.3f, auto R@5=%.3f", name,
                    row["user_choice_test"]["recall@5"], row["auto_test"]["recall@5"])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tuning.json").write_text(json.dumps({"best": best, "dev_search": log, "ablation": ablation,
                                                 "n_dev": len(dev), "n_test": len(test)}, indent=2), encoding="utf-8")
    pct = lambda x: f"{100 * x:.1f}"  # noqa: E731
    lines = ["# Retrieval settings: dev tuning and test ablation", "",
             f"Queries split by target product (seed {seed}): {len(dev)} dev (tuning) / {len(test)} test (reported). "
             "Objective on dev: Recall@5 of the two-step flow (user_choice).", "",
             f"Chosen settings: `{json.dumps(best)}`", "",
             "| Step | settings | user_choice R@1 | user_choice R@5 [95% CI] | user_choice R@10 | auto R@1 | auto R@5 | dev user_choice R@5 |",
             "|---|---|---|---|---|---|---|---|"]
    for row in ablation:
        u, a = row["user_choice_test"], row["auto_test"]
        lo, hi = u["recall@5_ci95"]
        on = {k: v for k, v in row["params"].items() if k in OFF and v} or "–"
        if on != "–" and row["params"].get("query_category_source") and (on.get("text_fusion_weight") or on.get("category_boost") or on.get("group_boost")):
            on["category"] = row["params"]["query_category_source"]
        lines.append(f"| {row['step']} | `{json.dumps(on) if on != '–' else on}` | {pct(u['recall@1'])} | {pct(u['recall@5'])} [{pct(lo)}–{pct(hi)}] | "
                     f"{pct(u['recall@10'])} | {pct(a['recall@1'])} | {pct(a['recall@5'])} | "
                     f"{pct(row['user_choice_dev']['recall@5'])} |")
    lines += ["", "Test split values in %. The catalog category used by the boost is predicted zero-shot for every "
              "catalog image (field `predicted_category`), not taken from annotations: distractor products have no "
              "annotated category, so using annotations would demote them artificially.", ""]
    (OUT / "tuning.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Best: %s. Report: %s", best, OUT / "tuning.md")


if __name__ == "__main__":
    main()
