"""Visual comparison of the pretrained and the fine-tuned model on the held-out DeepFashion2 products.

Uses exactly the held-out products and queries of the training run (split, seed and sampling are read
from its history.json), embeds them with both models and writes:

  summary.png        Recall@1/5/10 base vs fine-tuned, Recall@K curve, what happened to each query
                     (fixed / broken / found by both / missed by both)
  categories.png     Recall@5 per garment category, base vs fine-tuned
  examples_fixed.png    queries the base model missed (correct product not in top-5) and the
                        fine-tuned model finds; per example: consumer photo with the annotated item
                        outlined, top-5 shop items of each model, correct product framed green
  examples_broken.png   the opposite (shown for honesty)
  examples_random.png   random queries, no selection
  summary.md / results.json   numbers and a plain-language summary

Usage (Kaggle, after training):
  python training/compare_models.py --data-root /tmp/df2 --run /kaggle/working/ft
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `core`

from core.config import Settings  # noqa: E402
from training.train_df2 import Cropper, load_pairs, split_products  # noqa: E402

TOP = 5
GREEN, RED, GREY = "#2e9e44", "#d23c3c", "#9a9a9a"


def held_out(history: dict, data_root: Path, settings: Settings):
    """Held-out products and the sampled queries, exactly as in train_df2.evaluate."""
    args, seed = history["args"], history["seed"]
    excluded = {c.lower() for c in settings.catalog.excluded_categories}
    products = load_pairs(data_root / args["split"], excluded)
    keys = sorted(products)
    if args.get("max_products"):
        keys = random.Random(seed).sample(keys, min(args["max_products"], len(keys)))
    train_keys, val_keys = split_products(keys, args["val_fraction"], seed)
    if not val_keys:
        val_keys = keys
    gallery = [(k, e) for k in val_keys for e in products[k]["shop"]]
    queries = [(k, e) for k in val_keys for e in products[k]["user"]]
    if len(queries) > args["val_max_queries"]:
        queries = random.Random(seed).sample(queries, args["val_max_queries"])
    return gallery, queries


def embed_all(model, items, cropper, preprocess, device, batch_size: int) -> np.ndarray:
    import torch

    out = []
    model.eval()
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for i in range(0, len(items), batch_size):
            batch = torch.stack([preprocess(cropper(e)) for _, e in items[i : i + batch_size]]).to(device)
            out.append(torch.nn.functional.normalize(model.encode_image(batch).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def rank_products(g: np.ndarray, q: np.ndarray, gallery_keys: np.ndarray, queries) -> list[dict]:
    """Per query: rank of the correct product (None if absent) and the top-5 products with their best image."""
    res = []
    for vec, (target, _) in zip(q, queries):
        order = np.argsort(-(g @ vec))
        seen, ranked = set(), []
        for idx in order:
            k = gallery_keys[idx]
            if k not in seen:
                seen.add(k)
                ranked.append((k, int(idx)))
        pos = next((i + 1 for i, (k, _) in enumerate(ranked) if k == target), None)
        res.append({"rank": pos, "top": ranked[:TOP]})
    return res


def recall(ranks: list[int | None], k: int) -> float:
    return float(np.mean([r is not None and r <= k for r in ranks])) if ranks else 0.0


def outcome(rb: int | None, rf: int | None) -> str:
    hb, hf = rb is not None and rb <= TOP, rf is not None and rf <= TOP
    return {(False, True): "fixed", (True, False): "broken", (True, True): "both", (False, False): "neither"}[(hb, hf)]


# --- figures ---------------------------------------------------------------------------------


def plot_summary(rb, rf, outcomes, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    ks = (1, 5, 10)
    x = np.arange(len(ks))
    vb, vf = [recall(rb, k) for k in ks], [recall(rf, k) for k in ks]
    b1 = ax.bar(x - 0.2, vb, 0.4, label="pretrained", color=GREY)
    b2 = ax.bar(x + 0.2, vf, 0.4, label="fine-tuned", color=GREEN)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.1%}", ha="center", fontsize=9)
    for i, (a, b) in enumerate(zip(vb, vf)):
        ax.text(i, max(a, b) + 0.07, f"{(b - a) * 100:+.1f} pp", ha="center", fontweight="bold",
                color=GREEN if b >= a else RED)
    ax.set_xticks(x, [f"Recall@{k}" for k in ks])
    ax.set_ylim(0, 1.2)
    ax.set_title("Correct product found in top-K")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)

    ax = axes[1]
    kk = np.arange(1, 21)
    ax.plot(kk, [recall(rb, k) for k in kk], "o-", ms=3, color=GREY, label="pretrained")
    ax.plot(kk, [recall(rf, k) for k in kk], "o-", ms=3, color=GREEN, label="fine-tuned")
    ax.set_xlabel("K (number of results shown)")
    ax.set_ylabel("Recall@K")
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.grid(alpha=0.3)
    ax.set_title("Recall@K curve")
    ax.legend()

    ax = axes[2]
    labels = {"fixed": "missed → found\n(fixed)", "broken": "found → missed\n(broken)",
              "both": "found by both", "neither": "missed by both"}
    colors = {"fixed": GREEN, "broken": RED, "both": "#7aa6d6", "neither": "#d0d0d0"}
    names = ["fixed", "broken", "both", "neither"]
    counts = [outcomes.count(n) for n in names]
    bars = ax.barh([labels[n] for n in names], counts, color=[colors[n] for n in names])
    for b, c in zip(bars, counts):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {c} ({c / len(outcomes):.0%})", va="center")
    ax.invert_yaxis()
    ax.set_xlim(0, max(counts) * 1.3 if counts else 1)
    ax.set_title(f"Each query, top-{TOP}: base → fine-tuned")
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=150)
    plt.close(fig)


def plot_categories(per_cat: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    cats = sorted(per_cat, key=lambda c: -len(per_cat[c]))
    cats = [c for c in cats if len(per_cat[c]) >= 5]
    if not cats:
        return
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(cats) + 1.2))
    y = np.arange(len(cats))
    vb = [recall([r[0] for r in per_cat[c]], TOP) for c in cats]
    vf = [recall([r[1] for r in per_cat[c]], TOP) for c in cats]
    ax.barh(y - 0.2, vb, 0.4, color=GREY, label="pretrained")
    ax.barh(y + 0.2, vf, 0.4, color=GREEN, label="fine-tuned")
    for i, (a, b) in enumerate(zip(vb, vf)):
        ax.text(max(a, b) + 0.01, i, f"{(b - a) * 100:+.1f} pp", va="center", fontsize=9,
                color=GREEN if b >= a else RED)
    ax.set_yticks(y, [f"{c} (n={len(per_cat[c])})" for c in cats])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xlabel(f"Recall@{TOP}")
    ax.set_title(f"Recall@{TOP} by category")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "categories.png", dpi=150)
    plt.close(fig)


def outlined(e: dict, color=(46, 158, 68)):
    """Consumer photo with the annotated item outlined and labelled (as in DeepFashion2 figures)."""
    from PIL import Image, ImageDraw

    with Image.open(e["image"]) as img:
        im = img.convert("RGB")
    overlay = im.copy()
    draw = ImageDraw.Draw(overlay)
    w = max(2, im.width // 150)
    polys = [p for p in e["segmentation"] if len(p) >= 6]
    for p in polys:
        pts = [(p[i], p[i + 1]) for i in range(0, len(p) - 1, 2)]
        draw.polygon(pts, fill=color)
    im = Image.blend(im, overlay, 0.25)
    draw = ImageDraw.Draw(im)
    for p in polys:
        pts = [(p[i], p[i + 1]) for i in range(0, len(p) - 1, 2)]
        draw.line(pts + [pts[0]], fill=color, width=w)
    if not polys:
        draw.rectangle(e["bbox"], outline=color, width=w)
    x0, y0 = e["bbox"][0], max(0, e["bbox"][1] - 18)
    label = e.get("category_raw") or e.get("category") or ""
    tw = draw.textlength(label) if hasattr(draw, "textlength") else 8 * len(label)
    draw.rectangle([x0, y0, x0 + tw + 8, y0 + 16], fill=color)
    draw.text((x0 + 4, y0 + 2), label, fill="white")
    return im


def plot_examples(rows: list[int], queries, gallery, res_b, res_f, cropper, title: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    if not rows:
        return
    n = len(rows)
    fig, axes = plt.subplots(2 * n, TOP + 1, figsize=(2.3 * (TOP + 1), 2.5 * 2 * n))
    axes = np.atleast_2d(axes)
    for r, qi in enumerate(rows):
        target, qe = queries[qi]
        for line, (name, res) in enumerate((("pretrained", res_b[qi]), ("fine-tuned", res_f[qi]))):
            ax_row = axes[2 * r + line]
            ax = ax_row[0]
            ax.imshow(outlined(qe) if line == 0 else cropper(qe))
            rank = res["rank"]
            ax.set_title(("query (consumer photo)" if line == 0 else "item as embedded") , fontsize=8)
            ax.set_ylabel(f"{name}\ncorrect at #{rank if rank else '>all'}", fontsize=9,
                          color=GREEN if rank and rank <= TOP else RED, fontweight="bold")
            for j in range(TOP):
                ax = ax_row[j + 1]
                if j < len(res["top"]):
                    k, gi = res["top"][j]
                    ax.imshow(cropper(gallery[gi][1]))
                    hit = k == target
                    for s in ax.spines.values():
                        s.set_edgecolor(GREEN if hit else "#cccccc")
                        s.set_linewidth(5 if hit else 1)
                    ax.set_title(f"#{j + 1}" + (" ✓ correct" if hit else ""), fontsize=8, color=GREEN if hit else "black")
            for ax in ax_row:
                ax.set_xticks([])
                ax.set_yticks([])
    fig.suptitle(title, fontsize=12, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --- main ------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import open_clip
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--run", required=True, help="training output folder (history.json + *_visual.pt)")
    parser.add_argument("--checkpoint", default=None, help="default: <run>/best_visual.pt, else last_visual.pt")
    parser.add_argument("--out", default=None, help="default: <run>/compare")
    parser.add_argument("--examples", type=int, default=6, help="examples per figure")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)

    run = Path(args.run)
    out = Path(args.out) if args.out else run / "compare"
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (
        run / "best_visual.pt" if (run / "best_visual.pt").is_file() else run / "last_visual.pt")
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    settings = Settings()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gallery, queries = held_out(history, Path(args.data_root), settings)
    print(f"Held-out: {len(queries)} queries, {len(gallery)} shop images, "
          f"{len({k for k, _ in gallery})} products; fine-tuned weights: {ckpt_path}")
    cropper = Cropper(settings)
    model, _, preprocess = open_clip.create_model_and_transforms(history["model"])
    model = model.to(device)
    vecs = {}
    for name in ("pretrained", "fine-tuned"):
        if name == "fine-tuned":
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.visual.load_state_dict(ckpt["visual"])
        vecs[name] = (embed_all(model, gallery, cropper, preprocess, device, args.batch_size),
                      embed_all(model, queries, cropper, preprocess, device, args.batch_size))
    gkeys = np.array([k for k, _ in gallery])
    res_b = rank_products(*vecs["pretrained"], gkeys, queries)
    res_f = rank_products(*vecs["fine-tuned"], gkeys, queries)
    rb, rf = [r["rank"] for r in res_b], [r["rank"] for r in res_f]
    outcomes = [outcome(a, b) for a, b in zip(rb, rf)]

    per_cat = defaultdict(list)
    for (_, e), a, b in zip(queries, rb, rf):
        per_cat[e["category"]].append((a, b))

    plot_summary(rb, rf, outcomes, out)
    plot_categories(per_cat, out)
    rng = random.Random(history["seed"])
    big = 10**9
    fixed = sorted((i for i, o in enumerate(outcomes) if o == "fixed"), key=lambda i: (res_f[i]["rank"], -(rb[i] or big)))
    broken = sorted((i for i, o in enumerate(outcomes) if o == "broken"), key=lambda i: (rb[i], -(rf[i] or big)))
    sample = rng.sample(range(len(queries)), min(args.examples, len(queries)))
    plot_examples(fixed[: args.examples], queries, gallery, res_b, res_f, cropper,
                  "Fixed by fine-tuning: correct product (green frame) missing from the base top-5, found after", out / "examples_fixed.png")
    plot_examples(broken[: args.examples], queries, gallery, res_b, res_f, cropper,
                  "Broken by fine-tuning: found by the base model, lost after", out / "examples_broken.png")
    plot_examples(sample, queries, gallery, res_b, res_f, cropper, "Random queries (no selection)", out / "examples_random.png")

    n = len(queries)
    summary = {
        "checkpoint": str(ckpt_path), "queries": n, "gallery_images": len(gallery),
        "pretrained": {f"recall@{k}": recall(rb, k) for k in (1, 5, 10)},
        "fine_tuned": {f"recall@{k}": recall(rf, k) for k in (1, 5, 10)},
        "outcomes_top5": {o: outcomes.count(o) for o in ("fixed", "broken", "both", "neither")},
        "per_category_recall@5": {c: {"n": len(v), "pretrained": recall([a for a, _ in v], TOP),
                                      "fine_tuned": recall([b for _, b in v], TOP)} for c, v in per_cat.items()},
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pb, pf, oc = summary["pretrained"], summary["fine_tuned"], summary["outcomes_top5"]
    lines = [
        f"# Pretrained vs fine-tuned ({n} held-out consumer photos, {len(gallery)} shop images)", "",
        "| metric | pretrained | fine-tuned | change |", "|---|---|---|---|",
        *[f"| Recall@{k} | {pb[f'recall@{k}']:.1%} | {pf[f'recall@{k}']:.1%} | "
          f"{(pf[f'recall@{k}'] - pb[f'recall@{k}']) * 100:+.1f} pp |" for k in (1, 5, 10)], "",
        f"The correct shop product is in the first 5 results for {pb['recall@5']:.1%} of the photos with the "
        f"pretrained model and for {pf['recall@5']:.1%} after fine-tuning.",
        f"Of {n} photos: {oc['fixed']} fixed (missed before, found now), {oc['broken']} broken (found before, "
        f"missed now), {oc['both']} found by both, {oc['neither']} missed by both.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nFigures in {out}")


if __name__ == "__main__":
    main()
