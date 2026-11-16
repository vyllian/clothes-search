"""Fine-tuning of the FashionSigLIP image encoder on DeepFashion2 consumer-to-shop pairs (GPU, e.g. Kaggle).

Positive pair = a consumer (user) item and a shop item with the same `pair_id` and `style` > 0
(official DeepFashion2 retrieval protocol). Both items are cut out exactly as the search pipeline
does it (core.detector.extract_item: box + padding, pixels outside the mask -> white background,
pad to square), here with the annotated box and polygon instead of the detector output.

Training: the text tower and the first blocks of the image encoder stay frozen; the last
`--unfreeze-blocks` transformer blocks, the final norm and the pooling head are trained with the
symmetric contrastive loss (in-batch negatives, one pair per product per batch; --loss sigmoid for SigLIP). A held-out part of the
training split (by product) is used for model selection, so the DeepFashion2 validation split and
LookBench are never seen during training.

Output (`--out`): best_visual.pt (image encoder weights, loaded via `embedding.finetuned_weights`),
history.json (held-out Recall@1/5/10 and loss of the pretrained model and of every epoch, training
loss every 50 steps, arguments, seed). Plots and a base-vs-fine-tuned table: training/plot_history.py.
--init-from <checkpoint> continues training from a saved epoch (history of the earlier run is kept).

Usage (Kaggle notebook, GPU):
  !python training/train_df2.py --data-root /kaggle/input/deepfashion2 --out /kaggle/working/ft
  # quick CPU check on a few products:
  uv run python training/train_df2.py --data-root data/deepfashion2/raw --max-products 16 --batch-size 4 --epochs 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for `core`

from core.config import Settings  # noqa: E402
from core.deepfashion2 import item_mask, iter_items  # noqa: E402
from core.detector import extract_item  # noqa: E402

logger = logging.getLogger("train_df2")


# --- data ------------------------------------------------------------------------------------


def load_pairs(split_dir: Path, excluded: set[str]) -> dict[str, dict[str, list[dict]]]:
    """product key "pair-style" -> {"user": [items], "shop": [items]}, only products with both sides."""
    products: dict[str, dict[str, list[dict]]] = {}
    for e in iter_items(split_dir):
        if e["style"] <= 0 or e["category"] in excluded or e["source"] not in ("user", "shop"):
            continue
        products.setdefault(f"{e['pair_id']}-{e['style']}", {"user": [], "shop": []})[e["source"]].append(e)
    return {k: v for k, v in products.items() if v["user"] and v["shop"]}


def split_products(keys: list[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    def is_val(k: str) -> bool:
        return int(hashlib.sha256(f"{seed}:{k}".encode()).hexdigest()[:8], 16) / 2**32 < val_fraction

    val = [k for k in keys if is_val(k)]
    return [k for k in keys if not is_val(k)], val


class Cropper:
    """Item cut-out with the same parameters as the search pipeline (config/settings.yaml)."""

    def __init__(self, settings: Settings):
        cfg = settings.detector
        self.background, self.padding, self.square = tuple(cfg.background_color), cfg.crop_padding, cfg.pad_to_square

    def __call__(self, e: dict):
        from PIL import Image

        with Image.open(e["image"]) as img:
            image = img.convert("RGB")
        try:
            mask = item_mask(e["segmentation"], image.size)
            return extract_item(image, e["bbox"], mask, self.background, self.padding, self.square)
        except ValueError:  # degenerate box: fall back to the whole photo
            return image


class PairDataset:
    """One random (consumer, shop) pair per product; module-level so DataLoader workers can pickle it."""

    def __init__(self, products: dict, keys: list[str], cropper: Cropper, preprocess, seed: int):
        self.products, self.keys, self.cropper, self.preprocess, self.seed = products, keys, cropper, preprocess, seed
        self.epoch = 0

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        from PIL import ImageOps

        rng = random.Random(hash((self.seed, self.epoch, i)))
        p = self.products[self.keys[i]]
        user, shop = self.cropper(rng.choice(p["user"])), self.cropper(rng.choice(p["shop"]))
        if rng.random() < 0.5:
            user = ImageOps.mirror(user)
        return self.preprocess(user), self.preprocess(shop)


def make_train_dataset(products: dict, keys: list[str], cropper: Cropper, preprocess, seed: int) -> PairDataset:
    return PairDataset(products, keys, cropper, preprocess, seed)


# --- model -----------------------------------------------------------------------------------


def trainable_modules(visual, n_blocks: int) -> list:
    """Last n transformer blocks + final norm + pooling/projection head (timm or native OpenCLIP ViT)."""
    trunk = getattr(visual, "trunk", None)
    if trunk is not None:  # timm ViT (FashionSigLIP)
        mods = list(trunk.blocks[-n_blocks:]) if n_blocks else []
        mods += [m for m in (getattr(trunk, n, None) for n in ("norm", "attn_pool", "fc_norm", "head")) if m is not None]
        mods += [visual.head] if getattr(visual, "head", None) is not None else []
        return mods
    mods = list(visual.transformer.resblocks[-n_blocks:]) if n_blocks else []  # native OpenCLIP ViT
    return mods + [visual.ln_post]


def contrastive_loss(a, b, logit_scale, logit_bias=None):
    """Symmetric InfoNCE (CLIP loss): each consumer item must pick its shop item among the batch and vice versa.

    Default, because Marqo-FashionSigLIP was trained with a softmax-type contrastive loss (GCL): its
    logit_bias is 0 and logit_scale ~92, values that only make sense for a softmax loss.
    """
    import torch
    import torch.nn.functional as F

    logits = a @ b.T * logit_scale.exp().clamp(max=100)  # CLIP clamps the temperature at 100
    target = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def sigmoid_loss(a, b, logit_scale, logit_bias):
    """SigLIP loss: positives on the diagonal, every other pair in the batch is a negative."""
    import torch
    import torch.nn.functional as F

    logits = a @ b.T * logit_scale.exp() + (logit_bias if logit_bias is not None else 0.0)
    labels = 2 * torch.eye(len(a), device=a.device) - 1
    return -F.logsigmoid(labels * logits).sum() / len(a)


@np.errstate(all="ignore")
def evaluate(model, products: dict, keys: list[str], cropper, preprocess, device, max_queries: int, seed: int,
             batch_size: int, loss_fn=contrastive_loss) -> dict:
    """Consumer -> shop retrieval among the held-out products: Recall@1/5/10 by product."""
    import torch

    gallery = [(k, e) for k in keys for e in products[k]["shop"]]
    queries = [(k, e) for k in keys for e in products[k]["user"]]
    if len(queries) > max_queries:
        queries = random.Random(seed).sample(queries, max_queries)

    def embed(items):
        out = []
        model.eval()
        with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
            for i in range(0, len(items), batch_size):
                batch = torch.stack([preprocess(cropper(e)) for _, e in items[i : i + batch_size]]).to(device)
                out.append(torch.nn.functional.normalize(model.encode_image(batch).float(), dim=-1).cpu())
        return torch.cat(out).numpy()

    g, q = embed(gallery), embed(queries)
    gallery_keys = np.array([k for k, _ in gallery])

    # Held-out SigLIP loss (same definition as training): one consumer/shop pair per product,
    # batches of `batch_size`. Compared with the training loss it shows over-/under-fitting.
    first_shop = {}
    for i, k in enumerate(gallery_keys):
        first_shop.setdefault(k, i)
    pairs, seen = [], set()
    for j, (k, _) in enumerate(queries):
        if k not in seen and k in first_shop:
            seen.add(k)
            pairs.append((j, first_shop[k]))
    order = random.Random(seed).sample(pairs, len(pairs))
    val_losses = []
    with torch.no_grad():
        for i in range(0, len(order), batch_size):
            chunk = order[i : i + batch_size]
            if len(chunk) < 2:
                continue
            a = torch.from_numpy(q[[j for j, _ in chunk]]).to(device)
            b = torch.from_numpy(g[[m for _, m in chunk]]).to(device)
            val_losses.append(loss_fn(a, b, model.logit_scale, getattr(model, "logit_bias", None)).item())
    ranks = []
    for vec, (target, _) in zip(q, queries):
        order = gallery_keys[np.argsort(-(g @ vec))]
        _, first = np.unique(order, return_index=True)
        products_ranked = order[np.sort(first)]
        hit = np.nonzero(products_ranked == target)[0]
        ranks.append(int(hit[0]) + 1 if len(hit) else None)
    rec = lambda k: float(np.mean([r is not None and r <= k for r in ranks]))  # noqa: E731
    return {"queries": len(queries), "gallery_images": len(gallery), "products": len(keys),
            "recall@1": rec(1), "recall@5": rec(5), "recall@10": rec(10),
            "val_loss": float(np.mean(val_losses)) if val_losses else None}


# --- main ------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    import open_clip
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True, help="directory with <split>/{image,annos}")
    parser.add_argument("--split", default="train")
    parser.add_argument("--out", default="results/finetune")
    parser.add_argument("--model", default=None, help="OpenCLIP model (default: embedding.model_name from config)")
    parser.add_argument("--unfreeze-blocks", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--val-max-queries", type=int, default=2000)
    parser.add_argument("--max-products", type=int, default=None, help="limit products (quick checks)")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None, help="default: catalog.seed from config")
    parser.add_argument("--loss", choices=("contrastive", "sigmoid"), default="contrastive",
                        help="contrastive = symmetric InfoNCE (default); sigmoid = SigLIP loss (temperature/bias "
                             "re-initialized to 10/-10 when the model's bias is 0)")
    parser.add_argument("--init-from", default=None,
                        help="continue from a saved checkpoint (best_/last_visual.pt) instead of the pretrained weights")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    settings = Settings()
    seed = settings.catalog.seed if args.seed is None else args.seed
    model_name = args.model or settings.embedding.model_name
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    excluded = {c.lower() for c in settings.catalog.excluded_categories}
    products = load_pairs(Path(args.data_root) / args.split, excluded)
    keys = sorted(products)
    if args.max_products:
        keys = random.Random(seed).sample(keys, min(args.max_products, len(keys)))
    train_keys, val_keys = split_products(keys, args.val_fraction, seed)
    if not val_keys:  # tiny runs
        train_keys, val_keys = keys, keys
    logger.info("Products with pairs: %d train / %d held-out", len(train_keys), len(val_keys))

    model, _, preprocess = open_clip.create_model_and_transforms(model_name)
    init_meta = None
    if args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=True)
        if ckpt["meta"]["model"] != model_name:
            raise ValueError(f"{args.init_from} was trained from {ckpt['meta']['model']}, not {model_name}")
        model.visual.load_state_dict(ckpt["visual"])
        init_meta = ckpt["meta"]
        with torch.no_grad():  # loss temperature/bias are trained too (not part of the image encoder)
            if init_meta.get("logit_scale") is not None:
                model.logit_scale.fill_(init_meta["logit_scale"])
            if getattr(model, "logit_bias", None) is not None and init_meta.get("logit_bias") is not None:
                model.logit_bias.fill_(init_meta["logit_bias"])
        logger.info("Initialized from %s (epoch %s)", args.init_from, init_meta.get("epoch"))
    loss_fn = contrastive_loss if args.loss == "contrastive" else sigmoid_loss
    if args.loss == "sigmoid" and init_meta is None and abs(float(getattr(model, "logit_bias", 0.0) or 0.0)) < 1e-6:
        # Model not trained with a sigmoid loss: with bias 0 and scale ~92 every negative pair gets a huge
        # loss and the embedding space is pushed apart. Use the SigLIP paper initialization instead.
        with torch.no_grad():
            model.logit_scale.fill_(math.log(10.0))
            if getattr(model, "logit_bias", None) is not None:
                model.logit_bias.fill_(-10.0)
        logger.info("Sigmoid loss: logit_scale/bias re-initialized to 10/-10")
    model = model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    params = [p for m in trainable_modules(model.visual, args.unfreeze_blocks) for p in m.parameters()]
    temp = [model.logit_scale] + ([model.logit_bias] if getattr(model, "logit_bias", None) is not None else [])
    for p in params + temp:
        p.requires_grad = True
    logger.info("Trainable parameters: %.1fM of %.1fM (image encoder)",
                sum(p.numel() for p in params) / 1e6, sum(p.numel() for p in model.visual.parameters()) / 1e6)

    cropper = Cropper(settings)
    dataset = make_train_dataset(products, train_keys, cropper, preprocess, seed)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=len(train_keys) >= 2 * args.batch_size,
        num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=False,
        generator=torch.Generator().manual_seed(seed),
    )
    steps_per_epoch = len(loader)
    total = min(args.max_steps or math.inf, steps_per_epoch * args.epochs)
    warmup = max(1, int(total * args.warmup))
    optimizer = torch.optim.AdamW([{"params": params, "weight_decay": args.weight_decay},
                                   {"params": temp, "weight_decay": 0.0}], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    def run_eval(tag: str) -> dict:
        m = evaluate(model, products, val_keys, cropper, preprocess, device, args.val_max_queries, seed, args.batch_size,
                     loss_fn=loss_fn)
        logger.info("%s: held-out R@1=%.3f R@5=%.3f R@10=%.3f (%d queries)", tag, m["recall@1"], m["recall@5"],
                    m["recall@10"], m["queries"])
        return m

    history = {"args": vars(args), "seed": seed, "model": model_name, "epochs": [], "steps": [],
               "pretrained": run_eval("pretrained" if init_meta is None else "start (init-from)")}
    if init_meta is not None:
        # Continuation run: keep the earlier history so plots show the whole training from the base model.
        prev = Path(args.init_from).with_name("history.json")
        history["init_from"] = {"checkpoint": args.init_from, "meta": init_meta,
                                "previous": json.loads(prev.read_text(encoding="utf-8")) if prev.is_file() else None}
    best = history["pretrained"]["recall@5"]
    step, start = 0, time.perf_counter()
    for epoch in range(args.epochs):
        dataset.epoch = epoch
        model.train()
        losses = []
        for users, shops in loader:
            users, shops = users.to(device, non_blocking=True), shops.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                a = torch.nn.functional.normalize(model.encode_image(users), dim=-1)
                b = torch.nn.functional.normalize(model.encode_image(shops), dim=-1)
                loss = loss_fn(a.float(), b.float(), model.logit_scale, getattr(model, "logit_bias", None))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
            step += 1
            if step % 50 == 0:
                logger.info("epoch %d step %d/%s loss %.4f (%.1f steps/s)", epoch + 1, step, total,
                            float(np.mean(losses[-50:])), step / (time.perf_counter() - start))
                history["steps"].append({"step": step, "epoch": epoch + 1, "loss": float(np.mean(losses[-50:])),
                                         "lr": scheduler.get_last_lr()[0]})
            if args.max_steps and step >= args.max_steps:
                break
        metrics = {"epoch": epoch + 1, "loss": float(np.mean(losses)) if losses else None,
                   "elapsed_s": round(time.perf_counter() - start, 1), **run_eval(f"epoch {epoch + 1}")}
        history["epochs"].append(metrics)
        bias = getattr(model, "logit_bias", None)
        ckpt = {"visual": model.visual.state_dict(),
                "meta": {"model": model_name, "epoch": epoch + 1 + (init_meta or {}).get("epoch", 0), "seed": seed,
                         "held_out": metrics, "unfreeze_blocks": args.unfreeze_blocks,
                         "logit_scale": float(model.logit_scale.item()),
                         "logit_bias": float(bias.item()) if bias is not None else None}}
        torch.save(ckpt, out / "last_visual.pt")
        if metrics["recall@5"] > best:
            best = metrics["recall@5"]
            torch.save(ckpt, out / "best_visual.pt")
            logger.info("Saved %s (held-out R@5=%.3f)", out / "best_visual.pt", best)
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if args.max_steps and step >= args.max_steps:
            break
    if not (out / "best_visual.pt").is_file():
        logger.warning("No epoch improved over the pretrained model on the held-out products: best_visual.pt "
                       "not written (last_visual.pt holds the last epoch)")
    logger.info("Done in %.0f s. History: %s", time.perf_counter() - start, out / "history.json")


if __name__ == "__main__":
    main()
