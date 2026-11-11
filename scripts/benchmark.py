"""Performance benchmarks.

  api    – latency of full HTTP requests to a running API on the 100 fixed benchmark queries
           (original street photos): one-step POST /search and two-step POST /detect + POST /search.
           Acceptance criterion: mean one-step /search time <= 2 s.
  scale  – Qdrant scalability on synthetic vectors (catalog sizes beyond the dataset, up to 1M):
           HNSW search latency with and without payload filters, and ANN recall@10 vs exact search.

Usage:
  uv run uvicorn api.main:app --port 8000          # in another terminal
  uv run python -m scripts.benchmark api [--url http://localhost:8000]
  uv run python -m scripts.benchmark scale --n 200000 [--vectors perturbed|uniform] [--ef 0 256] [--keep]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from core import lookbench
from core.config import PROJECT_ROOT, get_settings
from core.detector import box_iou
from core.metrics import latency_stats
from scripts.environment import hardware, versions

logger = logging.getLogger("benchmark")
OUT = PROJECT_ROOT / "results" / "benchmark"


# --- API latency -----------------------------------------------------------------------------


def _choose_item(det: dict, query: dict, root: Path) -> str:
    """Simulated user choice in the two-step flow: the detected item matching the annotated target."""
    if not det["items"] or not query.get("bbox"):
        return "full"
    with Image.open(root / query["image"]) as orig:
        sx, sy = det["image_size"][0] / orig.width, det["image_size"][1] / orig.height
    x1, y1, x2, y2 = query["bbox"]
    target = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
    best = max(det["items"], key=lambda i: box_iou(tuple(i["box"]), target))
    return str(best["item_id"]) if box_iou(tuple(best["box"]), target) >= 0.3 else "full"


def cmd_api(args: argparse.Namespace) -> None:
    settings = get_settings()
    root = lookbench.data_dir(settings)
    queries = [q for q in lookbench.load_queries(settings) if q["benchmark"]][: args.n]
    client = httpx.Client(base_url=args.url, timeout=60)
    health = client.get("/health").json()
    if health.get("status") != "ok":
        raise SystemExit(f"API not healthy: {health}")

    def post_search(files=None, data=None):
        t = time.perf_counter()
        r = client.post("/search", files=files, data=data)
        r.raise_for_status()
        return (time.perf_counter() - t) * 1000, r.json()

    for q in queries[:3]:  # warm-up
        post_search(files={"file": ("q.jpg", (root / q["image"]).read_bytes(), "image/jpeg")})

    rows = []
    for i, q in enumerate(queries):
        data = (root / q["image"]).read_bytes()
        with Image.open(root / q["image"]) as im:
            size = im.size
        mime = "image/png" if q["image"].endswith(".png") else "image/jpeg"

        wall_1, body_1 = post_search(files={"file": ("q", data, mime)}, data={"k": "10"})
        t = time.perf_counter()
        det_resp = client.post("/detect", files={"file": ("q", data, mime)})
        det_resp.raise_for_status()
        det = det_resp.json()
        wall_detect = (time.perf_counter() - t) * 1000
        item = _choose_item(det, q, root)
        wall_2, body_2 = post_search(data={"image_id": det["image_id"], "item_id": item, "k": "10"})

        tm = body_1["timings_ms"]
        rows.append({
            "query_id": q["query_id"], "width": size[0], "height": size[1], "bytes": len(data),
            "one_step_wall_ms": round(wall_1, 1), "one_step_server_ms": body_1["processing_time_ms"],
            "vector_ms": round(sum(tm.get(s, 0.0) for s in ("decode", "detection", "extraction", "embedding")), 1),
            "detection_ms": tm.get("detection", 0.0), "embedding_ms": tm.get("embedding", 0.0), "search_ms": tm.get("search", 0.0),
            "detect_wall_ms": round(wall_detect, 1), "two_step_search_wall_ms": round(wall_2, 1),
            "two_step_total_wall_ms": round(wall_detect + wall_2, 1), "chosen_item": item,
            "target_in_top5": q["target_product_id"] in [r["product_id"] for r in body_2["results"][:5]],
        })
        if (i + 1) % 20 == 0:
            logger.info("%d/%d requests", i + 1, len(queries))

    stats = {key: latency_stats([r[key] for r in rows]) for key in (
        "one_step_wall_ms", "one_step_server_ms", "vector_ms", "detection_ms", "embedding_ms", "search_ms",
        "detect_wall_ms", "two_step_search_wall_ms", "two_step_total_wall_ms")}
    mean_one_step = stats["one_step_wall_ms"]["mean_ms"]
    result = {
        "n_requests": len(rows),
        "criterion": {"metric": "mean one-step /search wall time", "limit_ms": 2000, "value_ms": mean_one_step,
                      "met": mean_one_step <= 2000},
        "stats": stats,
        "image_sizes": {"median_megapixels": round(float(np.median([r["width"] * r["height"] / 1e6 for r in rows])), 2),
                        "max_megapixels": round(max(r["width"] * r["height"] / 1e6 for r in rows), 2)},
        "api": args.url, "health": health["components"],
        "environment": {"hardware": hardware(), "versions": versions(settings.qdrant.url)},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "api_benchmark.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT / "api_requests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    labels = {
        "one_step_wall_ms": "One-step POST /search (client wall time)",
        "one_step_server_ms": "One-step POST /search (server processing_time_ms)",
        "vector_ms": "  of which: query vector (decode + detection + extraction + embedding)",
        "detection_ms": "    detection",
        "embedding_ms": "    embedding",
        "search_ms": "  of which: Qdrant search",
        "detect_wall_ms": "Two-step: POST /detect",
        "two_step_search_wall_ms": "Two-step: POST /search (image_id + item_id)",
        "two_step_total_wall_ms": "Two-step: total",
    }
    lines = ["# API latency benchmark", "",
             f"{len(rows)} fixed benchmark queries (original street photos, median "
             f"{result['image_sizes']['median_megapixels']} MP, max {result['image_sizes']['max_megapixels']} MP), "
             "sequential requests, after 3 warm-up requests.", "",
             "| Measurement | median, ms | mean, ms | p95, ms | max, ms |", "|---|---|---|---|---|"]
    for key, label in labels.items():
        s = stats[key]
        lines.append(f"| {label} | {s['median_ms']} | {s['mean_ms']} | {s['p95_ms']} | {s['max_ms']} |")
    c = result["criterion"]
    lines += ["", f"**Criterion** mean one-step request ≤ 2000 ms: {c['value_ms']} ms – {'met' if c['met'] else 'NOT met'}.",
              "", "## Environment", "", "```", json.dumps(result["environment"], indent=2, ensure_ascii=False), "```", ""]
    (OUT / "api_report.md").write_text("\n".join(lines), encoding="utf-8")
    logger.info("Mean one-step /search: %.0f ms (criterion <= 2000 ms: %s). Report: %s",
                mean_one_step, c["met"], OUT / "api_report.md")


# --- Qdrant scalability ----------------------------------------------------------------------


def _unit_rows(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    v = rng.standard_normal((n, d), dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _anchors(client, collection: str) -> np.ndarray:
    """All vectors of an indexed catalog collection (real embeddings)."""
    rows, offset = [], None
    while True:
        points, offset = client.scroll(collection, limit=1000, offset=offset, with_vectors=True, with_payload=False)
        rows += [p.vector for p in points]
        if offset is None:
            return np.asarray(rows, dtype=np.float32)


def _perturbed_rows(rng: np.random.Generator, anchors: np.ndarray, n: int, noise: float) -> np.ndarray:
    """Real embeddings + Gaussian noise of relative norm `noise`: keeps the clustered structure of the catalog."""
    base = anchors[rng.integers(0, len(anchors), n)]
    v = base + rng.standard_normal(base.shape, dtype=np.float32) * (noise / np.sqrt(base.shape[1]))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def cmd_scale(args: argparse.Namespace) -> None:
    from qdrant_client import QdrantClient, models

    settings = get_settings()
    rng = np.random.default_rng(settings.catalog.seed)
    name, n = args.collection, args.n
    client = QdrantClient(url=settings.qdrant.url, prefer_grpc=True, timeout=600)
    if args.vectors == "perturbed":
        anchors = _anchors(client, args.source)
        d = anchors.shape[1]

        def make(m: int) -> np.ndarray:
            return _perturbed_rows(rng, anchors, m, args.noise)

        vectors_desc = (f"real catalog embeddings from '{args.source}' ({len(anchors):,}) + Gaussian noise "
                        f"(relative norm {args.noise}); queries generated the same way")
    else:
        d = args.dim

        def make(m: int) -> np.ndarray:
            return _unit_rows(rng, m, d)

        vectors_desc = "random unit vectors (uniform on the sphere), a worst case for HNSW; real embeddings are clustered"
    categories = ["coat", "jacket", "pants", "skirt", "dress", "shirt", "t-shirt", "shoes", "sweater", "shorts"]
    colors = ["black", "white", "gray", "blue", "red", "green", "beige", "brown"]

    if client.collection_exists(name):
        client.delete_collection(name)
    # Qdrant defaults (HNSW m=16, ef_construct=100; HNSW is built for segments > 20 MB).
    client.create_collection(name, vectors_config=models.VectorParams(size=d, distance=models.Distance.DOT))
    for field, schema in [("category", models.PayloadSchemaType.KEYWORD), ("color", models.PayloadSchemaType.KEYWORD),
                          ("price", models.PayloadSchemaType.FLOAT)]:
        client.create_payload_index(name, field, field_schema=schema, wait=True)

    t0 = time.perf_counter()
    batch = 5000
    for start in range(0, n, batch):
        m = min(batch, n - start)
        vecs = make(m)
        cats = rng.choice(categories, m)
        cols = rng.choice(colors, m)
        prices = np.round(rng.lognormal(4.0, 0.6, m), 2)
        client.upload_collection(
            name, vectors=vecs, ids=list(range(start, start + m)),
            payload=[{"category": str(c), "color": str(cl), "price": float(p)} for c, cl, p in zip(cats, cols, prices)],
            batch_size=1000, wait=False,
        )
        if (start // batch) % 20 == 0:
            logger.info("uploaded %d/%d", start + m, n)
    upload_s = time.perf_counter() - t0
    logger.info("Upload done in %.0fs, waiting for indexing...", upload_s)
    while True:
        info = client.get_collection(name)
        if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= 0.99 * n:
            break
        time.sleep(5)
    index_s = time.perf_counter() - t0 - upload_s
    info = client.get_collection(name)
    logger.info("Indexed %d vectors in %d segments (%.0fs)", info.indexed_vectors_count, info.segments_count, index_s)

    queries = make(args.queries)
    filters = {
        "no filter": None,
        "category": models.Filter(must=[models.FieldCondition(key="category", match=models.MatchValue(value="dress"))]),
        "category + color + price": models.Filter(must=[
            models.FieldCondition(key="category", match=models.MatchValue(value="coat")),
            models.FieldCondition(key="color", match=models.MatchAny(any=["black", "gray"])),
            models.FieldCondition(key="price", range=models.Range(lte=60.0)),
        ]),
    }
    exact_ids: dict[tuple[str, int], set] = {}
    results = {}
    for ef in args.ef:
        params = models.SearchParams(hnsw_ef=ef) if ef else None
        for label, flt in filters.items():
            times, recalls = [], []
            for i, q in enumerate(queries):
                t = time.perf_counter()
                hits = client.query_points(name, query=q.tolist(), limit=10, query_filter=flt, search_params=params).points
                times.append((time.perf_counter() - t) * 1000)
                if i < args.recall_queries:
                    if (label, i) not in exact_ids:
                        exact = client.query_points(name, query=q.tolist(), limit=10, query_filter=flt,
                                                    search_params=models.SearchParams(exact=True)).points
                        exact_ids[(label, i)] = {p.id for p in exact}
                    ids = exact_ids[(label, i)]
                    recalls.append(len(ids & {p.id for p in hits}) / max(1, len(ids)))
            matching = client.count(name, count_filter=flt, exact=True).count if flt else n
            key = f"{label} | ef={ef or 'default'}"
            results[key] = {"filter": label, "hnsw_ef": ef or "default", "matching_points": matching,
                            "latency": latency_stats(times), "ann_recall@10_vs_exact": round(float(np.mean(recalls)), 4)}
            logger.info("%s: %s, recall@10 vs exact %.3f", key, results[key]["latency"],
                        results[key]["ann_recall@10_vs_exact"])

    result = {
        "n_vectors": n, "dim": d, "segments": info.segments_count, "indexed_vectors": info.indexed_vectors_count,
        "upload_s": round(upload_s, 1), "indexing_s": round(index_s, 1),
        "raw_vectors_gb": round(n * d * 4 / 1e9, 2),
        "estimated_ram_1m_gb": round(1_000_000 * d * 4 * 1.5 / 1e9, 2),  # Qdrant sizing rule: vectors * 1.5
        "vectors": vectors_desc, "searches": results, "hnsw": "Qdrant defaults (m=16, ef_construct=100)",
        "environment": {"hardware": hardware(), "versions": versions(settings.qdrant.url)},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"scale_{n}_{args.vectors}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# Qdrant scale benchmark: {n:,} synthetic vectors (d = {d})", "",
             f"HNSW with Qdrant defaults, {info.segments_count} segments, {info.indexed_vectors_count:,} indexed vectors. "
             f"Upload {upload_s:.0f} s, indexing {index_s:.0f} s. Raw vectors {result['raw_vectors_gb']} GB; "
             f"estimated RAM for 1M vectors ≈ {result['estimated_ram_1m_gb']} GB.", "",
             f"Vectors: {vectors_desc}.", "",
             "| Filter | hnsw_ef | matching points | median, ms | mean, ms | p95, ms | ANN recall@10 vs exact |",
             "|---|---|---|---|---|---|---|"]
    for r in results.values():
        lat = r["latency"]
        lines.append(f"| {r['filter']} | {r['hnsw_ef']} | {r['matching_points']:,} | {lat['median_ms']} | "
                     f"{lat['mean_ms']} | {lat['p95_ms']} | {r['ann_recall@10_vs_exact']:.3f} |")
    lines += ["", "Sequential single-client queries over gRPC, Qdrant in Docker on the same laptop. Query vector "
              "construction (detector + embedding) is not included, see the API benchmark.", ""]
    (OUT / f"scale_{n}_{args.vectors}.md").write_text("\n".join(lines), encoding="utf-8")
    if not args.keep:
        client.delete_collection(name)
    logger.info("Report: %s", OUT / f"scale_{n}_{args.vectors}.md")


def main(argv: list[str] | None = None) -> None:
    settings = get_settings()
    logging.basicConfig(level=settings.logging.level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("api", help="HTTP latency of the running API")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--n", type=int, default=100)
    p = sub.add_parser("scale", help="Qdrant scalability on synthetic vectors")
    p.add_argument("--n", type=int, default=200_000)
    p.add_argument("--vectors", choices=["perturbed", "uniform"], default="perturbed",
                   help="perturbed: real catalog embeddings + noise (default); uniform: random unit vectors")
    p.add_argument("--source", default="products", help="collection with real embeddings (for --vectors perturbed)")
    p.add_argument("--noise", type=float, default=0.5, help="relative noise norm (for --vectors perturbed)")
    p.add_argument("--dim", type=int, default=768, help="vector size (for --vectors uniform)")
    p.add_argument("--ef", type=int, nargs="+", default=[0, 256], help="hnsw_ef values to test (0 = Qdrant default)")
    p.add_argument("--queries", type=int, default=200)
    p.add_argument("--recall-queries", type=int, default=50)
    p.add_argument("--collection", default="scale_test")
    p.add_argument("--keep", action="store_true")
    args = parser.parse_args(argv)
    {"api": cmd_api, "scale": cmd_scale}[args.cmd](args)


if __name__ == "__main__":
    main()
