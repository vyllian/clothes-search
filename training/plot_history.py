"""Plots and a metrics table from a fine-tuning history.json (train_df2.py).

Shows the pretrained (base) model next to every epoch: held-out Recall@1/5/10, the held-out loss
and the training loss. Continuation runs (--init-from) are merged with the earlier history, so the
plots always start from the base model.

Usage:
  python training/plot_history.py /kaggle/working/ft/history.json
  uv run python training/plot_history.py results/finetune/history.json --out results/finetune/plots

Output (default: <history dir>/plots): loss.png, recall.png, metrics.md, metrics.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

METRICS = ("recall@1", "recall@5", "recall@10")


def flatten(history: dict) -> tuple[dict, list[dict], list[dict]]:
    """Base-model metrics and all epochs/steps across continuation runs, oldest first."""
    chain = [history]
    while (chain[-1].get("init_from") or {}).get("previous"):
        chain.append(chain[-1]["init_from"]["previous"])
    chain.reverse()
    epochs, steps = [], []
    epoch_off = step_off = 0
    for run in chain:
        for e in run["epochs"]:
            epochs.append({**e, "epoch": e["epoch"] + epoch_off})
        for s in run.get("steps", []):
            steps.append({**s, "step": s["step"] + step_off, "epoch": s["epoch"] + epoch_off})
        epoch_off += len(run["epochs"])
        step_off = steps[-1]["step"] if steps else step_off
    if chain[0].get("init_from"):
        print("note: the earliest run was itself initialized from a checkpoint without history; "
              "'pretrained' below is that checkpoint, not the base model")
    return chain[0]["pretrained"], epochs, steps


def table(base: dict, epochs: list[dict]) -> list[dict]:
    best = max(epochs, key=lambda e: e["recall@5"]) if epochs else None
    if best is not None and best["recall@5"] <= base["recall@5"]:
        best = None  # same rule as train_df2.py: best_visual.pt only when the base model is beaten
    rows = [{"model": "pretrained (base)", "epoch": 0, **{m: base[m] for m in METRICS},
             "val_loss": base.get("val_loss"), "train_loss": None}]
    for e in epochs:
        rows.append({"model": "fine-tuned" + (" (best)" if e is best else ""), "epoch": e["epoch"],
                     **{m: e[m] for m in METRICS}, "val_loss": e.get("val_loss"), "train_loss": e.get("loss")})
    for r in rows:
        r["delta_recall@5"] = r["recall@5"] - base["recall@5"]
    return rows


def verdict(base: dict, epochs: list[dict]) -> str:
    """Plain reading of the curves to decide whether more training is worthwhile."""
    if not epochs:
        return "No finished epochs."
    best = max(epochs, key=lambda e: e["recall@5"])
    lines = [f"Best epoch {best['epoch']}: held-out R@5 {best['recall@5']:.3f} vs base {base['recall@5']:.3f} "
             f"({best['recall@5'] - base['recall@5']:+.3f})."]
    if best["recall@5"] < base["recall@5"] - 0.005:
        lines.append("Every epoch is worse than the pretrained model, already after the first one: the training "
                     "setup is wrong (loss, learning rate), not the number of epochs. Do not use these weights.")
        return " ".join(lines)
    if len(epochs) >= 2:
        last, prev = epochs[-1], epochs[-2]
        d = last["recall@5"] - prev["recall@5"]
        vl = (last.get("val_loss"), prev.get("val_loss"))
        lines.append(f"Last epoch change: R@5 {d:+.3f}" + (f", held-out loss {vl[0] - vl[1]:+.4f}" if None not in vl else "") + ".")
        if d > 0.005:
            lines.append("R@5 is still rising: more epochs (--init-from last_visual.pt) are likely to help.")
        elif d < -0.005 or (None not in vl and vl[0] > vl[1]):
            lines.append("R@5 falls or held-out loss rises: over-fitting, keep the best epoch, do not train longer.")
        else:
            lines.append("R@5 has levelled off: further epochs are unlikely to help much.")
    else:
        lines.append("One epoch only: run at least two to see the trend.")
    return "\n".join(lines)


def plot(base: dict, epochs: list[dict], steps: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Loss: training loss (smoothed over 50 steps) and held-out loss per epoch.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if steps:
        ax.plot([s["step"] for s in steps], [s["loss"] for s in steps], label="training loss (mean of 50 steps)", lw=1)
    ends, run_steps = [], {}
    for s in steps:
        run_steps[s["epoch"]] = s["step"]
    for e in epochs:
        ends.append(run_steps.get(e["epoch"], e["epoch"]))
    if base.get("val_loss") is not None and epochs and all(e.get("val_loss") is not None for e in epochs):
        ax.plot([0] + ends, [base["val_loss"]] + [e["val_loss"] for e in epochs], "o-", label="held-out loss (per epoch)")
    for x in ends:
        ax.axvline(x, color="grey", lw=0.5, ls=":")
    ax.set_xlabel("step")
    ax.set_ylabel("SigLIP loss")
    ax.set_title("Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "loss.png", dpi=150)
    plt.close(fig)

    # Recall per epoch (epoch 0 = pretrained model), base level dashed.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = [0] + [e["epoch"] for e in epochs]
    for m in METRICS:
        line, = ax.plot(xs, [base[m]] + [e[m] for e in epochs], "o-", label=m)
        ax.axhline(base[m], color=line.get_color(), ls="--", lw=0.8, alpha=0.6)
    ax.set_xticks(xs)
    ax.set_xlabel("epoch (0 = pretrained model)")
    ax.set_ylabel("held-out recall (by product)")
    ax.set_ylim(0, 1)
    ax.set_title("Held-out retrieval: pretrained vs fine-tuned")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "recall.png", dpi=150)
    plt.close(fig)


def fmt(v) -> str:
    return "-" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("history")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    path = Path(args.history)
    out = Path(args.out) if args.out else path.parent / "plots"
    out.mkdir(parents=True, exist_ok=True)

    history = json.loads(path.read_text(encoding="utf-8"))
    base, epochs, steps = flatten(history)
    rows = table(base, epochs)
    cols = ["model", "epoch", *METRICS, "delta_recall@5", "val_loss", "train_loss"]
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    md = [f"Held-out products: {base.get('products')}, queries: {base.get('queries')}, "
          f"gallery images: {base.get('gallery_images')}", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]
    md += ["", verdict(base, epochs)]
    (out / "metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    plot(base, epochs, steps, out)
    print("\n".join(md))
    print(f"\nSaved: {out / 'loss.png'}, {out / 'recall.png'}, {out / 'metrics.md'}, {out / 'metrics.csv'}")


if __name__ == "__main__":
    main()
