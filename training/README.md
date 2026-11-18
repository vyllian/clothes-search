# Fine-tuning on DeepFashion2 (Kaggle GPU)

`train_df2.py` fine-tunes the image encoder of Marqo-FashionSigLIP on DeepFashion2 consumer-to-shop
pairs (same `pair_id` and `style` > 0). Items are cut out with the same code as the search pipeline
(`core.detector.extract_item`, parameters from `config/settings.yaml`), using the annotated box and
polygon. The last `--unfreeze-blocks` blocks + head are trained with a symmetric contrastive (InfoNCE) loss,
matching how Marqo-FashionSigLIP was trained (its logit_bias is 0, so the SigLIP sigmoid loss with the
model's own temperature/bias destroys the embedding space; `--loss sigmoid` re-initializes them); 5% of the
training products are held out for model selection. The DeepFashion2 validation split (our test
catalog) and LookBench are not used during training.

The notebook [kaggle_df2.ipynb](kaggle_df2.ipynb) runs the steps below.

## 1. Kaggle notebook

- New Notebook → Settings: **Accelerator GPU** (T4 ×2 or P100), **Internet on**.
- Add-ons → Secrets: `DF2_ZIP_PASSWORD` (the password from the DeepFashion2 authors). The password
  stays in Kaggle secrets and is never written to the notebook.
- If the GitHub repository is private, also add a secret `GH_TOKEN` (or `GITHUB_TOKEN`; fine-grained, this repository only, Contents: read-only), or upload
  the folders `core/`, `config/`, `training/` as a private Kaggle dataset instead of cloning.

## 2. Data

DeepFashion2 is downloaded inside Kaggle from the authors' Google Drive links (see their README):
only `train.zip` is needed for training. Check free disk space with `!df -h` first; unpack to
a scratch folder outside `/kaggle/working` (20 GB limit), e.g. `/tmp/df2`, so that the layout is `<root>/train/{image,annos}`.
DeepFashion2 is licensed for non-commercial research only: keep any uploaded copy private.

## 3. Training

```bash
pip install open_clip_torch pydantic-settings pyyaml
python training/train_df2.py --data-root /tmp/df2 --out /kaggle/working/ft \
    --epochs 3 --batch-size 128 --unfreeze-blocks 4 --lr 1e-5 --workers 4
```

The log prints held-out Recall@1/5/10 of the pretrained model first, then after every epoch.
`best_visual.pt` is written only when an epoch beats the pretrained model (`last_visual.pt` always).
Quick check before a long run: add `--max-products 2000 --epochs 1`.

Base vs fine-tuned table and plots (held-out Recall@1/5/10 per epoch with epoch 0 = pretrained model,
training and held-out loss), plus a short reading of the trend (keep training / levelled off / over-fitting):

```bash
python training/plot_history.py /kaggle/working/ft/history.json   # -> ft/plots/{recall,loss}.png, metrics.md/.csv
```

Visual comparison of both models on the same held-out photos (summary bars, Recall@K curve,
per-category Recall@5, example grids with the item outlined and the top-5 of each model):

```bash
python training/compare_models.py --data-root /tmp/df2 --run /kaggle/working/ft   # -> ft/compare/
```

Run the full training as **Save Version → Save & Run All**: it runs in the background and keeps
`/kaggle/working` as the version's Output. An interactive session loses `/tmp` (the data) and
`/kaggle/working` when it ends, so all cells must then run again. To train further later, add the
previous version's Output as Input and continue with
`--init-from /kaggle/input/<notebook>/ft/last_visual.pt` (the earlier epochs stay in the plots).

## 4. Back on the laptop

Download `best_visual.pt` to `models/fashionsiglip_df2.pt` (and `history.json` to `results/finetune/`),
then index new collections — the existing ones stay untouched, so switching is zero-downtime:

```powershell
$env:CS_EMBEDDING__FINETUNED_WEIGHTS = "models/fashionsiglip_df2.pt"
$env:CS_QDRANT__COLLECTION = "products_ft"                     # LookBench catalog
uv run python -m scripts.import_catalog index --recreate
$env:CS_CATALOG__DATA_DIR = "data/deepfashion2"; $env:CS_QDRANT__COLLECTION = "df2_products_ft"
uv run python -m scripts.import_catalog index --recreate
Remove-Item Env:CS_EMBEDDING__FINETUNED_WEIGHTS, Env:CS_QDRANT__COLLECTION, Env:CS_CATALOG__DATA_DIR
$sys = "fashionsiglip+yolov8s-df2", "fashionsiglip-ft-df2+yolov8s-df2"
uv run python -m scripts.evaluate --split test --systems $sys --out results/eval_lookbench_test   # LookBench
$env:CS_CATALOG__DATA_DIR = "data/deepfashion2"
uv run python -m scripts.evaluate --sample 2000 --collection-prefix df2_ --systems $sys --out results/eval_df2
```
