"""Retrieval quality evaluation on LookBench RealStreetLook test queries.

Every query is a full street photo with a known target product. For each system (embedding model
+ detector + Qdrant collection built with the same pipeline) the query is processed in several modes:

  auto         one-step search: the detector picks the most confident in-scope item
  user_choice  two-step search (/detect -> user picks an item -> /search), simulated: the detected
               item that overlaps the annotated target box best (IoU >= 0.3); if the detector missed
               the target, the user can only choose "whole photo"
  gt_box       the annotated target box (upper bound for the detector)
  full_image   no detector: the whole photo (fragment vs full photo comparison)

Metrics: Recall@1/5/10, Precision@1/5/10 (exact product) and category Precision@5/10,
mAP@10 (= MRR@10, one relevant product per query), NDCG@10 (graded: target=2, same category=1),
top-1 accuracy and Recall@5 with 95% bootstrap CI (1000 resamples), latency of building the query
vector. Results: results/eval/{metrics.csv, metrics.json, per_query.csv, by_category.csv, report.md}.

Usage:
  uv run python -m scripts.evaluate                       # all systems whose collections exist
  uv run python -m scripts.evaluate --limit 100           # quick run on the first 100 queries
  uv run python -m scripts.evaluate --sample 2000         # seeded random sample (large query sets, e.g. DeepFashion2)
  uv run python -m scripts.evaluate --check-repro 100     # + re-run 100 queries, compare metrics
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from core import lookbench
from core.config import PROJECT_ROOT, Settings, get_settings
from core.detector import ClothingDetector, box_iou
from core.embedder import ImageEmbedder
from core.indexer import create_client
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
from core.pipeline import VisionPipeline
from core.search import Searcher
from core.timing import StageTimer
from scripts.environment import hardware, versions

logger = logging.getLogger("evaluate")

K = 10
USER_CHOICE_MIN_IOU = 0.3
DEV_FRACTION = 0.3


def split_queries(queries: list[dict], split: str, seed: int, dev_fraction: float = DEV_FRACTION) -> list[dict]:
    """Deterministic dev/test split by target product (all photos of one product land in one part).

    `dev` is used only to choose retrieval settings (scripts/tune_retrieval.py); results are
    reported on `test`, so the tuned values are not fitted to the reported queries.
    """
    if split == "all":
        return queries

    def is_dev(q: dict) -> bool:
        h = hashlib.sha256(f"{seed}:{q['target_product_id']}".encode()).hexdigest()
        return int(h[:8], 16) / 2**32 < dev_fraction

    return [q for q in queries if is_dev(q) == (split == "dev")]


def choose_user_item(detections: list, bbox) -> tuple[int | None, float]:
    """Simulated user choice in the two-step flow: the detected item overlapping the target best."""
    best, best_iou = None, 0.0
    for i, d in enumerate(detections):
        iou = box_iou(d.box, bbox) if bbox else 0.0
        if iou > best_iou:
            best, best_iou = i, iou
    return (best, best_iou) if best is not None and best_iou >= USER_CHOICE_MIN_IOU else (None, best_iou)


@dataclass
class SystemSpec:
    name: str
    description: str
    collection: str
    model_name: str
    pretrained: str | None
    detector_weights: str | None
    modes: list[str]
    finetuned_weights: str | None = None


def default_systems(settings: Settings, prefix: str = "") -> list[SystemSpec]:
    """Systems to compare; `prefix` selects the collections of another dataset (e.g. "df2_")."""
    siglip = settings.embedding.model_name
    systems = [
        SystemSpec("fashionsiglip+yolov8s-df2", "Marqo-FashionSigLIP + YOLOv8s-seg (DeepFashion2) – default config",
                   "products", siglip, settings.embedding.pretrained, settings.detector.weights_path,
                   ["auto", "user_choice", "gt_box", "full_image"]),
        SystemSpec("fashionsiglip+yolov8s-df2 (HNSW forced)",
                   "same as the default system, collection cloned with HNSW built for all segments "
                   "(Qdrant defaults use exact search for a catalog of this size)",
                   "products_hnsw", siglip, settings.embedding.pretrained, settings.detector.weights_path,
                   ["auto", "user_choice"]),
        SystemSpec("fashionsiglip+yolov8n-fashionpedia", "Marqo-FashionSigLIP + YOLOv8n-seg (Fashionpedia, with shoes)",
                   "products_userseg", siglip, settings.embedding.pretrained, "models/user_yolo_seg/best.pt",
                   ["auto", "user_choice"]),
        SystemSpec("fashionsiglip-ft-df2+yolov8s-df2",
                   "Marqo-FashionSigLIP fine-tuned on DeepFashion2 train pairs (training/train_df2.py) + YOLOv8s-seg",
                   "products_ft", siglip, settings.embedding.pretrained, settings.detector.weights_path,
                   ["auto", "user_choice", "gt_box", "full_image"], "models/fashionsiglip_df2.pt"),
        SystemSpec("clip-vit-b16 (baseline)", "OpenAI CLIP ViT-B/16, no detector, full photos",
                   "products_clip_b16", "ViT-B-16", "openai", None, ["full_image"]),
    ]
    for s in systems:
        s.collection = prefix + s.collection
    return systems


@dataclass
class QueryResult:
    query_id: str
    system: str
    mode: str
    category: str
    rank: int | None
    ranked_ids: list[str]
    ranked_categories: list[str | None]
    vector_ms: float | None = None
    detection_found: bool | None = None
    chosen: str | None = None  # user_choice: "item" / "full_image"
    extra: dict = field(default_factory=dict)


# --- evaluation ------------------------------------------------------------------------------


def _scaled_bbox(query: dict, image: Image.Image, root: Path) -> tuple[float, float, float, float] | None:
    """Annotated bbox is in original pixels; the loaded image may be downscaled."""
    if not query.get("bbox"):
        return None
    with Image.open(root / query["image"]) as orig:
        sx, sy = image.width / orig.width, image.height / orig.height
    x1, y1, x2, y2 = query["bbox"]
    return x1 * sx, y1 * sy, x2 * sx, y2 * sy


def evaluate_system(spec: SystemSpec, queries: list[dict], settings: Settings, embedders: dict) -> list[QueryResult]:
    client = create_client(settings)
    if not client.collection_exists(spec.collection):
        logger.warning("Skipping %s: collection '%s' does not exist (index it first)", spec.name, spec.collection)
        return []

    sys_settings = settings.model_copy(deep=True)
    sys_settings.qdrant.collection = spec.collection
    sys_settings.search.collapse_duplicates = None  # score the dataset's own product ids, duplicates included
    key = (spec.model_name, spec.pretrained, spec.finetuned_weights)
    if key not in embedders:
        ft = str(settings.resolve_path(spec.finetuned_weights)) if spec.finetuned_weights else None
        embedders[key] = ImageEmbedder(spec.model_name, spec.pretrained, settings.resolve_device(),
                                       settings.embedding.batch_size, finetuned_weights=ft)
    embedder = embedders[key]
    detector = None
    if spec.detector_weights:
        sys_settings.detector.weights_path = spec.detector_weights
        detector = ClothingDetector(str(settings.resolve_path(spec.detector_weights)), sys_settings.detector, settings.resolve_device())
    pipeline = VisionPipeline(embedder, detector, sys_settings)
    searcher = Searcher(client, sys_settings)
    load = lookbench.image_loader(settings)
    root = lookbench.data_dir(settings)

    results = []
    start = time.perf_counter()
    for qi, q in enumerate(queries):
        image = load(q["image"])
        timer = StageTimer()
        detections = pipeline.detect(image, timer) if detector else []
        bbox = _scaled_bbox(q, image, root)

        items, metas = [], []
        for mode in spec.modes:
            meta: dict = {}
            if mode == "auto":
                item, info = pipeline.prepare(image, detections=detections, timer=timer)
            elif mode == "user_choice":
                best, best_iou = choose_user_item(detections, bbox)
                if best is not None:
                    item, info = pipeline.prepare(image, detections=detections, item_index=best)
                    meta["chosen"], meta["iou"] = "item", round(best_iou, 3)
                else:
                    item, info = pipeline.prepare(image, detections=detections, full_image=True)
                    meta["chosen"] = "full_image"
            elif mode == "gt_box":
                item, info = pipeline.prepare(image, detections=detections, box=bbox)
            elif mode == "full_image":
                item, info = pipeline.prepare(image, detections=detections, full_image=True)
            else:
                raise ValueError(mode)
            meta["detection_found"] = info.found
            meta["used_class"] = info.used_class
            items.append(item)
            metas.append(meta)

        # Latency of building the query vector as in one-step search: detection + extraction + embedding.
        t = time.perf_counter()
        first_vec = embedder.embed([items[0]])
        embed_ms = (time.perf_counter() - t) * 1000
        vectors = np.concatenate([first_vec, embedder.embed(items[1:])]) if len(items) > 1 else first_vec
        # timer holds detection + extraction of the first mode only (other modes reuse the detections)
        vector_ms = sum(timer.stages.values()) + embed_ms

        for mode, vec, meta in zip(spec.modes, vectors, metas):
            query, query_category = pipeline.query_vector(vec, meta.pop("used_class"))
            hits = searcher.search(query, k=K, query_category=query_category)
            ids = [h.product_id for h in hits]
            results.append(QueryResult(
                query_id=q["query_id"], system=spec.name, mode=mode, category=q["category"],
                rank=rank_of(q["target_product_id"], ids), ranked_ids=ids,
                ranked_categories=[h.metadata.get("category") for h in hits],
                vector_ms=vector_ms if mode == spec.modes[0] else None,
                detection_found=meta.get("detection_found"), chosen=meta.get("chosen"),
                extra={k: v for k, v in meta.items() if k not in ("detection_found", "chosen")},
            ))
        if (qi + 1) % 50 == 0:
            rate = (qi + 1) / (time.perf_counter() - start)
            logger.info("%s: %d/%d queries (%.1f q/s)", spec.name, qi + 1, len(queries), rate)
    return results


# --- aggregation -----------------------------------------------------------------------------


def aggregate(results: list[QueryResult], targets: dict[str, str], same_category_counts: Counter, seed: int) -> dict:
    top1 = [recall_at_k(r.rank, 1) for r in results]
    r5 = [recall_at_k(r.rank, 5) for r in results]
    m: dict = {"n_queries": len(results)}
    for k in (1, 5, 10):
        m[f"recall@{k}"] = float(np.mean([recall_at_k(r.rank, k) for r in results]))
    for k in (1, 5, 10):
        m[f"precision@{k}"] = float(np.mean([precision_at_k([pid == targets[r.query_id] for pid in r.ranked_ids], k) for r in results]))
    for k in (5, 10):
        m[f"category_precision@{k}"] = float(np.mean([precision_at_k([c == r.category for c in r.ranked_categories], k) for r in results]))
    m["mAP@10"] = float(np.mean([average_precision_at_k([pid == targets[r.query_id] for pid in r.ranked_ids], K, 1) for r in results]))
    m["ndcg@10"] = float(np.mean([
        ndcg_at_k(graded_gains(r.ranked_ids, r.ranked_categories, targets[r.query_id], r.category),
                  ideal_graded_gains(same_category_counts[r.category], K), K)
        for r in results
    ]))
    acc, lo, hi = bootstrap_ci(top1, 1000, seed)
    m["top1_accuracy"], m["top1_ci95"] = acc, [lo, hi]
    acc5, lo5, hi5 = bootstrap_ci(r5, 1000, seed)
    m["recall@5_ci95"] = [lo5, hi5]
    m["detection_found_rate"] = float(np.mean([bool(r.detection_found) for r in results]))
    chosen = [r.chosen for r in results if r.chosen]
    if chosen:
        m["user_choice_item_rate"] = chosen.count("item") / len(chosen)
    vec = [r.vector_ms for r in results if r.vector_ms is not None]
    if vec:
        m["vector_latency"] = latency_stats(vec)
    return m


def by_category(results: list[QueryResult]) -> list[dict]:
    groups: dict[str, list[QueryResult]] = defaultdict(list)
    for r in results:
        groups[r.category].append(r)
    return sorted(
        ({"category": c, "n": len(rs), "recall@1": float(np.mean([recall_at_k(r.rank, 1) for r in rs])),
          "recall@5": float(np.mean([recall_at_k(r.rank, 5) for r in rs]))} for c, rs in groups.items()),
        key=lambda x: -x["n"],
    )


# --- report ----------------------------------------------------------------------------------


def _dataset_name(manifest: dict) -> str:
    src = manifest.get("source", {})
    if src.get("dataset") == "DeepFashion2":
        return f"DeepFashion2 {src.get('split')}, consumer photos -> shop items"
    return "LookBench RealStreetLook, full street photos"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def write_report(out: Path, metrics: dict, cats: dict, env: dict, manifest: dict, systems: list[SystemSpec],
                 repro: dict | None, args: argparse.Namespace) -> None:
    lines = [
        "# Retrieval quality evaluation",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M')} · seed {env['seed']} · K = {K} · "
        f"queries: {metrics[next(iter(metrics))]['n_queries']} ({_dataset_name(manifest)}; split: {env['split']}" + (f", random sample of {env['sample']} (seed {env['seed']})" if env.get('sample') else "") + ")",
        "",
        f"Retrieval settings: `{json.dumps(env['config']['retrieval'])}`",
        "",
        f"Catalog: {manifest.get('catalog_products')} products / {manifest.get('catalog_images')} images "
        f"({manifest.get('catalog_products_labeled')} labeled + {manifest.get('catalog_products_noise')} distractors). "
        f"Source: `{manifest.get('source', {}).get('repo')}` @ `{manifest.get('source', {}).get('revision', '')[:10]}`.",
        "",
        "## Results",
        "",
        "| System | Mode | Top-1 acc. [95% CI] | R@5 [95% CI] | R@10 | mAP@10 | NDCG@10 | CatP@10 | P@5 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, m in metrics.items():
        system, mode = key.split(" | ")
        lo, hi = m["top1_ci95"]
        lo5, hi5 = m["recall@5_ci95"]
        lines.append(
            f"| {system} | {mode} | {_pct(m['top1_accuracy'])} [{_pct(lo)}–{_pct(hi)}] | {_pct(m['recall@5'])} "
            f"[{_pct(lo5)}–{_pct(hi5)}] | {_pct(m['recall@10'])} | {m['mAP@10']:.3f} | {m['ndcg@10']:.3f} | "
            f"{_pct(m['category_precision@10'])} | {m['precision@5']:.3f} |"
        )
    lines += [
        "",
        "Values in %, except mAP@10 / NDCG@10 / P@5. P@K counts the exact target product only "
        "(one relevant product per query, so P@5 ≤ 0.2); CatP@10 is the share of results in the query's category.",
        "",
        "Modes: **auto** – detector picks the most confident item; **user_choice** – two-step flow, the user picks "
        f"the detected item matching the target (IoU ≥ {USER_CHOICE_MIN_IOU}), otherwise the whole photo; "
        "**gt_box** – annotated target box; **full_image** – no detector.",
        "",
        "## Acceptance criterion Recall@5 ≥ 0.70",
        "",
    ]
    for key, m in metrics.items():
        status = "met" if m["recall@5"] >= 0.70 else "not met"
        lines.append(f"- {key}: Recall@5 = {m['recall@5']:.3f} – {status}")
    lines += ["", "## Query vector latency (detection + extraction + embedding)", "",
              "| System | n | median, ms | mean, ms | p95, ms |", "|---|---|---|---|---|"]
    for key, m in metrics.items():
        lat = m.get("vector_latency")
        if lat:
            lines.append(f"| {key.split(' | ')[0]} | {lat['n']} | {lat['median_ms']} | {lat['mean_ms']} | {lat['p95_ms']} |")
    lines += ["", "Full `/search` request latency is measured by `scripts/benchmark.py` (see results/benchmark).", ""]

    main_key = next(iter(cats))
    lines += [f"## Recall by category ({main_key})", "", "| Category | n | R@1 | R@5 |", "|---|---|---|---|"]
    for c in cats[main_key]:
        lines.append(f"| {c['category']} | {c['n']} | {_pct(c['recall@1'])} | {_pct(c['recall@5'])} |")

    if repro:
        lines += ["", "## Reproducibility", "",
                  f"Re-run of {repro['n_queries']} queries ({repro['key']}); max relative difference of metrics: "
                  f"{100 * repro['max_rel_diff']:.2f}% (requirement: within ±5%).", ""]
        for k, (a, b) in repro["pairs"].items():
            lines.append(f"- {k}: {a:.4f} vs {b:.4f}")

    lines += ["", "## Systems", ""]
    for s in systems:
        lines.append(f"- **{s.name}** – {s.description}; collection `{s.collection}`")
    lines += ["", "## Environment", "", "```", json.dumps(env, indent=2, ensure_ascii=False), "```", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    settings = get_settings()
    logging.basicConfig(level=settings.logging.level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N queries")
    parser.add_argument("--systems", nargs="*", default=None, help="subset of system names")
    parser.add_argument("--check-repro", type=int, default=0, metavar="N",
                        help="re-run the first system on N queries and compare metrics")
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all",
                        help=f"query subset: dev ({DEV_FRACTION * 100:.0f}%% of target products, for tuning) / test / all")
    parser.add_argument("--sample", type=int, default=None, metavar="N",
                        help="evaluate a random sample of N queries (fixed by catalog.seed, same for every system)")
    parser.add_argument("--collection-prefix", default="",
                        help='prefix of the Qdrant collections, e.g. "df2_" for DeepFashion2 (data dir via CS_CATALOG__DATA_DIR)')
    parser.add_argument("--out", default=str(PROJECT_ROOT / "results" / "eval"))
    args = parser.parse_args(argv)

    seed = settings.catalog.seed
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass

    queries = split_queries(lookbench.load_queries(settings), args.split, settings.catalog.seed)
    if args.sample and args.sample < len(queries):
        rng = np.random.default_rng(settings.catalog.seed)
        keep = np.sort(rng.choice(len(queries), size=args.sample, replace=False))
        queries = [queries[i] for i in keep]
    if args.limit:
        queries = queries[: args.limit]
    products = lookbench.load_products(settings=settings)
    same_category_counts = Counter(p.metadata.get("category") for p in products if p.metadata.get("category"))
    targets = {q["query_id"]: q["target_product_id"] for q in queries}
    systems = [s for s in default_systems(settings, args.collection_prefix) if not args.systems or s.name in args.systems]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    embedders: dict = {}
    all_results: list[QueryResult] = []
    metrics, cats = {}, {}
    for spec in systems:
        logger.info("Evaluating %s on %d queries (modes: %s)", spec.name, len(queries), ", ".join(spec.modes))
        res = evaluate_system(spec, queries, settings, embedders)
        all_results += res
        for mode in spec.modes:
            subset = [r for r in res if r.mode == mode]
            if subset:
                key = f"{spec.name} | {mode}"
                metrics[key] = aggregate(subset, targets, same_category_counts, seed)
                cats[key] = by_category(subset)
                logger.info("%s: R@1=%.3f R@5=%.3f", key, metrics[key]["recall@1"], metrics[key]["recall@5"])
    if not metrics:
        sys.exit("No system could be evaluated (are the Qdrant collections indexed?)")

    repro = None
    if args.check_repro:
        spec = systems[0]
        subset_q = queries[: args.check_repro]
        rerun = evaluate_system(spec, subset_q, settings, embedders)
        mode = "user_choice" if "user_choice" in spec.modes else spec.modes[0]
        key = f"{spec.name} | {mode}"
        ids = {q["query_id"] for q in subset_q}
        first = aggregate([r for r in all_results if r.system == spec.name and r.mode == mode and r.query_id in ids],
                          targets, same_category_counts, seed)
        second = aggregate([r for r in rerun if r.mode == mode], targets, same_category_counts, seed)
        names = ["recall@1", "recall@5", "recall@10", "mAP@10", "ndcg@10"]
        pairs = {n: (first[n], second[n]) for n in names}
        rel = [abs(a - b) / a for a, b in pairs.values() if a > 0]
        repro = {"key": key, "n_queries": len(subset_q), "pairs": pairs, "max_rel_diff": max(rel) if rel else 0.0}
        logger.info("Reproducibility: max relative difference %.4f", repro["max_rel_diff"])

    env = {"seed": seed, "hardware": hardware(), "versions": versions(settings.qdrant.url),
           "config": {"detector": settings.detector.model_dump(), "embedding": settings.embedding.model_dump(),
                      "hnsw": settings.qdrant.hnsw.model_dump(), "retrieval": settings.retrieval.model_dump()},
           "split": args.split, "sample": args.sample}
    manifest_path = lookbench.data_dir(settings) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    (out / "metrics.json").write_text(json.dumps({"metrics": metrics, "by_category": cats, "reproducibility": repro,
                                                  "environment": env}, indent=2, ensure_ascii=False), encoding="utf-8")
    flat_keys = ["n_queries", "top1_accuracy", "recall@1", "recall@5", "recall@10", "precision@1", "precision@5",
                 "precision@10", "category_precision@5", "category_precision@10", "mAP@10", "ndcg@10",
                 "detection_found_rate"]
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "mode", *flat_keys, "top1_ci95_low", "top1_ci95_high", "recall@5_ci95_low", "recall@5_ci95_high"])
        for key, m in metrics.items():
            w.writerow([*key.split(" | "), *[m.get(k) for k in flat_keys], *m["top1_ci95"], *m["recall@5_ci95"]])
    with (out / "per_query.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "system", "mode", "category", "target", "rank", "top5", "detection_found", "chosen", "vector_ms"])
        for r in all_results:
            w.writerow([r.query_id, r.system, r.mode, r.category, targets[r.query_id], r.rank or "",
                        " ".join(r.ranked_ids[:5]), r.detection_found, r.chosen or "",
                        "" if r.vector_ms is None else round(r.vector_ms, 1)])
    with (out / "by_category.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "mode", "category", "n", "recall@1", "recall@5"])
        for key, rows in cats.items():
            for c in rows:
                w.writerow([*key.split(" | "), c["category"], c["n"], c["recall@1"], c["recall@5"]])
    write_report(out, metrics, cats, env, manifest, systems, repro, args)
    logger.info("Report: %s", out / "report.md")


if __name__ == "__main__":
    main()
