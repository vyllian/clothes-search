"""Quality of the item cut-out (YOLOv8-seg detection + mask) against DeepFashion2 annotations.

For a seeded sample of annotated items of one split it runs the detector exactly as the system does
and compares the chosen detection with the ground-truth item:

  catalog (shop photos)   item chosen with the product category as hint (as during indexing);
                          no compatible detection -> the whole photo is indexed
  query, user choice      the detection that overlaps the target best (what a user would click)
  query, auto             the most confident in-scope detection (one-step search)

Metrics: share of items found (box IoU >= 0.5), box IoU and mask IoU of found items, share where a
different item / the whole photo was used, mask pixels lost (target pixels outside the predicted
mask) and extra (predicted pixels outside the target). Also saves a grid of the worst catalog
cut-outs next to the annotated ones.

Usage:
  uv run python -m scripts.cutout_quality --n 600
  # -> results/cutout_quality/{report.md, items.csv, worst_catalog.png}
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from core.config import PROJECT_ROOT, get_settings
from core.deepfashion2 import item_mask, iter_items, raw_dir
from core.detector import ClothingDetector, box_iou, extract_item, select_detection

logger = logging.getLogger("cutout_quality")


def mask_iou(a: np.ndarray | None, b: np.ndarray | None) -> tuple[float | None, float | None, float | None]:
    """IoU, share of `b` (ground truth) missed by `a`, share of `a` outside `b`."""
    if a is None or b is None or a.shape != b.shape or not b.any():
        return None, None, None
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union), float(1 - inter / b.sum()), float((a.sum() - inter) / max(a.sum(), 1))


def evaluate_item(entry: dict, detections: list, mode: str, size: tuple[int, int]) -> dict:
    gt_box, gt_mask = entry["bbox"], item_mask(entry["segmentation"], size)
    if mode == "catalog":
        chosen = select_detection(detections, "max_confidence", entry["category"])
    elif mode == "user_choice":
        chosen = max(detections, key=lambda d: box_iou(d.box, gt_box), default=None)
        if chosen is not None and box_iou(chosen.box, gt_box) < 0.3:
            chosen = None  # the evaluation's user would pick "whole photo"
    else:
        chosen = select_detection(detections, "max_confidence")
    row = {"mode": mode, "image": entry["name"], "item": entry["item"], "category": entry["category"],
           "detections": len(detections), "chosen_class": chosen.class_name if chosen else "", "box_iou": 0.0,
           "mask_iou": None, "mask_missed": None, "mask_extra": None}
    if chosen is None:
        row["outcome"] = "whole photo"
        return row
    row["box_iou"] = round(box_iou(chosen.box, gt_box), 4)
    row["outcome"] = "found" if row["box_iou"] >= 0.5 else "other item"
    m_iou, missed, extra = mask_iou(chosen.mask, gt_mask)
    row.update(mask_iou=m_iou, mask_missed=missed, mask_extra=extra)
    row["_chosen"] = chosen
    return row


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    found = [r for r in rows if r["outcome"] == "found"]
    with_mask = [r for r in found if r["mask_iou"] is not None]

    def med(key, rs):
        return round(float(np.median([r[key] for r in rs])), 3) if rs else None

    def mean(key, rs):
        return round(float(np.mean([r[key] for r in rs])), 3) if rs else None

    return {
        "n": n,
        "found": round(len(found) / n, 3),
        "other_item": round(sum(r["outcome"] == "other item" for r in rows) / n, 3),
        "whole_photo": round(sum(r["outcome"] == "whole photo" for r in rows) / n, 3),
        "box_iou_median": med("box_iou", found),
        "mask_iou_median": med("mask_iou", with_mask),
        "mask_iou_mean": mean("mask_iou", with_mask),
        "mask_iou_lt_0.7": round(sum(r["mask_iou"] < 0.7 for r in with_mask) / max(len(with_mask), 1), 3),
        "mask_missed_mean": mean("mask_missed", with_mask),
        "mask_extra_mean": mean("mask_extra", with_mask),
    }


def worst_grid(rows: list[dict], images: dict, out: Path, settings, k: int = 8) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from core.deepfashion2 import item_mask as gt_mask_of

    bad = sorted([r for r in rows if r.get("_chosen") is not None and r["mask_iou"] is not None],
                 key=lambda r: r["mask_iou"])[:k]
    if not bad:
        return
    cfg = settings.detector
    fig, axes = plt.subplots(3, len(bad), figsize=(2.3 * len(bad), 7.5))
    axes = np.atleast_2d(axes).reshape(3, len(bad))
    for j, r in enumerate(bad):
        image, entry = images[(r["image"], r["item"])]
        gt = extract_item(image, entry["bbox"], gt_mask_of(entry["segmentation"], image.size), tuple(cfg.background_color),
                          cfg.crop_padding, cfg.pad_to_square)
        det = r["_chosen"]
        pred = extract_item(image, det.box, det.mask, tuple(cfg.background_color), cfg.crop_padding, cfg.pad_to_square)
        for i, (im, title) in enumerate([(image, f"{r['category']}"), (gt, "annotation"),
                                         (pred, f"detector, mask IoU {r['mask_iou']:.2f}")]):
            axes[i, j].imshow(im)
            axes[i, j].set_title(title, fontsize=8)
            axes[i, j].axis("off")
    fig.suptitle("Worst catalog cut-outs: photo / annotated item / what was indexed", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--n", type=int, default=600, help="items per side (catalog / queries)")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "results" / "cutout_quality"))
    args = parser.parse_args(argv)
    settings = get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    excluded = {c.lower() for c in settings.catalog.excluded_categories}

    shop, consumer = [], []
    for e in iter_items(raw_dir(args.split, settings)):
        if e["category"] in excluded:
            continue
        if e["source"] == "shop":
            shop.append(e)
        elif e["style"] > 0:
            consumer.append(e)
    rng = random.Random(settings.catalog.seed)
    samples = {"catalog": rng.sample(shop, min(args.n, len(shop))),
               "query": rng.sample(consumer, min(args.n, len(consumer)))}

    detector = ClothingDetector(str(settings.resolve_path(settings.detector.weights_path)), settings.detector)
    rows, images, start = [], {}, time.perf_counter()
    for side, entries in samples.items():
        for i, entry in enumerate(entries):
            image = Image.open(entry["image"]).convert("RGB")
            detections = [d for d in detector.detect(image) if d.category not in excluded]
            modes = ["catalog"] if side == "catalog" else ["user_choice", "auto"]
            for mode in modes:
                rows.append(evaluate_item(entry, detections, mode, image.size))
            if side == "catalog":
                images[(entry["name"], entry["item"])] = (image, entry)
            if (i + 1) % 100 == 0:
                logger.info("%s: %d/%d", side, i + 1, len(entries))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {mode: summarize([r for r in rows if r["mode"] == mode]) for mode in ("catalog", "user_choice", "auto")}
    by_cat = {}
    for r in rows:
        if r["mode"] == "catalog":
            by_cat.setdefault(r["category"], []).append(r)
    cat_summary = {c: summarize(rs) for c, rs in sorted(by_cat.items(), key=lambda x: -len(x[1])) if len(rs) >= 10}

    cols = ["mode", "image", "item", "category", "detections", "chosen_class", "outcome", "box_iou", "mask_iou",
            "mask_missed", "mask_extra"]
    with (out / "items.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    keys = list(next(iter(summary.values())).keys())
    md = [f"# Cut-out quality: YOLOv8s-seg vs DeepFashion2 {args.split} annotations", "",
          f"Seeded sample (seed {settings.catalog.seed}) of {args.n} shop items and {args.n} consumer items; "
          f"{time.perf_counter() - start:.0f} s. Found = chosen detection with box IoU >= 0.5 to the annotated item; "
          "IoU and pixel shares are over found items.", "",
          "| side | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    md += [f"| {m} | " + " | ".join(str(s[k]) for k in keys) + " |" for m, s in summary.items()]
    md += ["", "## Catalog side by category", "", "| category | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 1)]
    md += [f"| {c} | " + " | ".join(str(s[k]) for k in keys) + " |" for c, s in cat_summary.items()]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"overall": summary, "catalog_by_category": cat_summary}, indent=2),
                                      encoding="utf-8")
    worst_grid([r for r in rows if r["mode"] == "catalog"], images, out / "worst_catalog.png", settings)
    print("\n".join(md))


if __name__ == "__main__":
    main()
