# clothes-search

Prototype of visual clothing search for online stores based on multimodal embeddings
(master's thesis prototype). A user photo is segmented with YOLOv8-seg, the item is cut out
with background removal, embedded with Marqo-FashionSigLIP, and matched against the
catalog in Qdrant (HNSW, dot product on L2-normalized vectors) with optional metadata filters.
The store is simulated: the catalog is built from the public LookBench dataset.

> Status: stages 1–6 done (pipeline, catalog import, filtered search, REST API, evaluation and benchmarks),
> fine-tuning on DeepFashion2 and the final evaluation on two datasets done.
> Web UI (PoC) — done: http://localhost:8000/ (see [Web UI](#web-ui-poc)).

## Layout

```
api/        REST API (FastAPI): routes, validation, errors, API-key security, detection cache
web/        web UI (PoC): static page served by the API at / (assets under /assets)
core/       config, image_io, categories, detector, embedder, pipeline, catalog, ingest, indexer, search, lookbench
scripts/    import_catalog, evaluate (retrieval quality), benchmark (API latency, scale), environment
tests/      unit tests (fake models, in-memory Qdrant) and an integration test
config/     settings.yaml (overridable via CS_* env vars)
models/     model weights (git-ignored)
data/       datasets, prepared catalog and test queries (git-ignored)
results/    reports (git-ignored)
```

## Setup (Windows, everything on drive D)

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (PowerShell):
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
2. Keep caches and the Python interpreter on drive D (once, in a new terminal):
   ```powershell
   setx UV_CACHE_DIR D:\clothes-search\.cache\uv
   setx UV_PYTHON_INSTALL_DIR D:\clothes-search\.cache\python
   setx HF_HOME D:\clothes-search\.cache\hf
   ```
3. Install Python 3.11 and dependencies (CPU build of PyTorch):
   ```powershell
   cd D:\clothes-search
   uv sync
   ```
4. Put detector weights into `models/` (see [models/README.md](models/README.md)).
5. Start Qdrant:
   ```powershell
   docker compose up -d qdrant
   ```

## Catalog import

```powershell
uv run python -m scripts.import_catalog download          # pinned LookBench files (~0.55 GB)
uv run python -m scripts.import_catalog prepare           # catalog + test queries + data/manifest.json
uv run python -m scripts.import_catalog index --recreate  # ~1 h on a laptop CPU for 9 391 images
```

`index` is idempotent (deterministic point ids); `--skip-existing` resumes an interrupted run.
New products can also be added at runtime through the admin API, without restarting the service.

Metadata policy: category/material/style come from the dataset annotations; `color` is estimated
from item pixels (`color_source: "estimated"`); `brand` and `price` do not exist in the dataset and
are generated deterministically for filter demos, marked `synthetic: true`. Out-of-scope categories
(bags, glasses, belts, ...) are excluded (`catalog.excluded_categories`).

## REST API

```powershell
$env:CS_API__API_KEY = "change-me"
uv run uvicorn api.main:app --port 8000      # or: docker compose up -d
```

Interactive docs: http://localhost:8000/docs

| Operation | Access | Purpose |
|---|---|---|
| `POST /detect` | public | step 1: detect clothing items on a photo, returns `image_id` + items (with thumbnails) |
| `POST /search` | public | search by `image_id` + `item_id` (step 2) or directly by `file` (one step) |
| `POST /products` | API key | add a product (images + metadata JSON), indexed immediately |
| `PUT /products/{id}` | API key | replace images and/or update metadata (`null` removes a field) |
| `DELETE /products/{id}` | API key | remove a product from the index |
| `POST /catalog/import` | API key | batch indexing from LookBench |
| `GET /filters` | public | filter values present in the catalog (categories, colors, brands, ...) and the price range |
| `GET /health` | public | API, Qdrant and model status (503 if Qdrant is unavailable) |
| `GET /images/{image_url}` | public | catalog product images |

Two-step search (the user chooses which garment to search for):

```bash
curl -F "file=@photo.jpg" localhost:8000/detect
# {"image_id": "x9YV...", "items": [{"item_id": 0, "label": "Pants", ...}, {"item_id": 1, "label": "Shirt", ...}], ...}
curl -F "image_id=x9YV..." -F "item_id=1" -F "k=10" -F 'filters={"price": {"lte": 100}}' localhost:8000/search
```

`item_id` may also be `"full"` (search by the whole photo). `image_id` lives in memory for 10 minutes.
Filters: `{"category": "dress", "color": ["black", "red"], "price": {"lte": 100}}` — scalar = exact
match, list = any of, `{gt,gte,lt,lte}` = range; allowed fields are listed in `search.filter_fields`.
Errors are JSON `{"error": "...", "detail": "..."}`: 400 invalid input, 401 API key, 404 not found,
409 product exists, 503 Qdrant unavailable. Uploaded photos are downscaled to 1600 px (longer side);
boxes in responses refer to `image_size` returned by `/detect`.

### DeepFashion2 (consumer-to-shop)

DeepFashion2 is distributed by its authors after a request form
([github.com/switchablenorms/DeepFashion2](https://github.com/switchablenorms/DeepFashion2)). Unpack a split to
`data/deepfashion2/raw/<split>/{image,annos}` and build a separate catalog and collection:

```powershell
$env:CS_CATALOG__DATA_DIR = "data/deepfashion2"; $env:CS_QDRANT__COLLECTION = "df2_products"
uv run python -m scripts.import_catalog prepare-df2 --split validation   # [--max-queries 2000]
uv run python -m scripts.import_catalog index --recreate
uv run python -m scripts.evaluate --collection-prefix df2_ --systems "fashionsiglip+yolov8s-df2"
```

Catalog = shop items (product `df2-<pair_id>-<style>`, shop items with style 0 kept as distractors),
queries = consumer items with style > 0 (official retrieval protocol: same `pair_id` and `style`).
Images are hard-linked from the raw split, so no extra disk space is used on the same drive.

## Web UI (PoC)

A single static page (`web/`, plain HTML/CSS/JS, no build step) served by the same API process. The demo
uses the primary dataset, the DeepFashion2 catalog, with the fine-tuned model:

```powershell
$env:CS_CATALOG__DATA_DIR = "data/deepfashion2"; $env:CS_QDRANT__COLLECTION = "df2_products_ft"
$env:CS_EMBEDDING__FINETUNED_WEIGHTS = "models/fashionsiglip_df2.pt"
uv run uvicorn api.main:app --port 8000
# open http://localhost:8000/
```

(Base model: `CS_QDRANT__COLLECTION=df2_products` without the weights; LookBench catalog: `products` / `products_ft`
without `CS_CATALOG__DATA_DIR`.)

The page opens with the upload as its only focus; after the first search that column moves into a
sidebar next to the results (View Transitions API where supported, instant switch otherwise).
Flow: upload a photo (file picker, drag and drop or Ctrl+V) → `POST /detect` outlines the detected items
on the photo and lists them (dropdown, boxes, thumbnails; plus "whole photo") → choose an item → optional
filters → `POST /search` shows the products with image, similarity, category, color, brand, price and
the time per stage.

- The category is taken from the chosen item: a switch "only <category>" restricts the search to it (on
  by default). If the catalog has no such label (the detector says *shirt*, the DeepFashion2 catalog says
  *t-shirt*), the catalog categories of the same body zone (upper / lower / full body) are used.
- Other filters: colors, brand, price range, number of results (input, default 5); their values come from `GET /filters`,
  so the page works with any collection.
- Products listed twice in a dataset with the same photo (LookBench: 801 images shared by 580 products)
  are shown once (`search.collapse_duplicates`, cosine ≥ 0.995 between the best images); the evaluation
  scripts disable this to score the dataset's own product ids.
- Clicking a result opens its details (all catalog metadata, which fields are generated or estimated,
  similarity, how the photo was indexed) next to the query item.
- An expired `image_id` is detected again transparently; the page is served with `Cache-Control: no-cache`.
- Only public endpoints are used; the admin API is not exposed in the UI.

## Real shop catalog (H&M + Myntra)

Besides the research datasets, the demo can search a catalog of **real products**: H&M (Kaggle
competition "H&M Personalized Fashion Recommendations", non-commercial / academic use) and Myntra
("Fashion Product Images Dataset", `paramaggarwal/fashion-product-images-dataset`), merged into one
collection by `core/shops.py`. Only garments in scope are kept (H&M upper / lower / full body; Myntra
apparel), one product per H&M article (model + colour) or Myntra style.

Metadata comes from the shops: title, description, brand (H&M; Myntra brand name, or the first word of
the product name when the style JSON is missing - marked `brand_source: title`), colour (the shop's colour
name mapped to the basic filter colours, original kept in `color_name`), gender, department / season /
usage, link to the product page (may be outdated). Prices: Myntra only, in INR (`currency`); the H&M
competition prices are scaled, so H&M products have none. Nothing is generated (`index --no-synthetic`).
There are no consumer photos with known matches for these shops, so this catalog is for the demo only;
retrieval quality is measured on DeepFashion2 and LookBench.

The demo collection `shops_ft` holds **H&M only** (73,098 products); Myntra was indexed once and then
left out of the demo. Myntra support stays in `prepare-shops`: it is used when `--myntra` is given or
`styles.csv` is found under `--search-root`.

Embedding ~90k images on the laptop CPU would take 12-15 h, so it runs on a Kaggle GPU
([training/kaggle_shops.ipynb](training/kaggle_shops.ipynb), ~1-1.5 h): `prepare-shops` builds the catalog
(images resized to 512 px), `index --export-dir` runs the same pipeline (detector -> cut-out -> fine-tuned
FashionSigLIP) and writes vectors + payloads to files instead of Qdrant. On the laptop:

```powershell
# unpack shops_catalog.zip (Kaggle output) into data/shops
Expand-Archive shops_catalog.zip -DestinationPath data/shops
$env:CS_CATALOG__DATA_DIR = "data/shops"; $env:CS_QDRANT__COLLECTION = "shops_ft"
uv run python -m scripts.import_catalog load --dir data/shops/vectors --recreate   # a few minutes
$env:CS_EMBEDDING__FINETUNED_WEIGHTS = "models/fashionsiglip_df2.pt"
uv run uvicorn api.main:app --port 8000
```

In the web UI the shop catalog adds the filters "for whom" (gender) and "shop", shows real titles and
prices and links to the product pages.

## Evaluation and benchmarks

```powershell
# comparison collections (only needed for the comparison systems, ~45-55 min each)
$env:CS_EMBEDDING__MODEL_NAME="ViT-B-16"; $env:CS_EMBEDDING__PRETRAINED="openai"; $env:CS_DETECTOR__ENABLED="false"
$env:CS_QDRANT__COLLECTION="products_clip_b16"; uv run python -m scripts.import_catalog index --recreate
# (new terminal) user detector
$env:CS_DETECTOR__WEIGHTS_PATH="models/user_yolo_seg/best.pt"; $env:CS_QDRANT__COLLECTION="products_userseg"
uv run python -m scripts.import_catalog index --recreate
uv run python -m scripts.import_catalog clone --source products --target products_hnsw   # forced HNSW

uv run python -m scripts.evaluate --check-repro 100     # -> results/eval/ (report.md, metrics.csv/json, per_query.csv)
uv run python -m scripts.benchmark api                  # API must be running -> results/benchmark/api_report.md
uv run python -m scripts.benchmark scale --n 200000     # synthetic vectors -> results/benchmark/scale_200000.md
```

`evaluate` runs every system on all 886 LookBench street-photo queries (seed 42, K = 10) in the modes
`auto` (detector picks the item), `user_choice` (two-step flow, simulated choice of the target item),
`gt_box` (annotated box, upper bound for the detector) and `full_image`; `--systems` / `--limit` narrow it.

Results on this laptop (Ryzen 5 7430U, CPU only), catalog 7 267 products / 9 391 images incl. 6 361 distractors:

| System | Mode | Top-1 | R@5 [95% CI] | R@10 | mAP@10 |
|---|---|---|---|---|---|
| FashionSigLIP + YOLOv8s-seg DF2 | auto | 20.5 | 31.3 [27.9–34.2] | 34.9 | 0.253 |
| FashionSigLIP + YOLOv8s-seg DF2 | user_choice | 34.0 | **54.0** [50.6–57.1] | 59.9 | 0.428 |
| FashionSigLIP + YOLOv8s-seg DF2 | gt_box | 36.0 | 57.1 [53.6–60.2] | 63.5 | 0.454 |
| FashionSigLIP, no detector | full_image | 26.1 | 46.3 [42.9–49.7] | 54.4 | 0.349 |
| same, forced HNSW | user_choice | 34.1 | 54.0 [50.6–57.0] | 59.9 | 0.428 |
| FashionSigLIP + YOLOv8n-seg Fashionpedia | user_choice | 32.1 | 50.9 [47.7–54.3] | 56.1 | 0.400 |
| CLIP ViT-B/16 (baseline), no detector | full_image | 16.6 | 29.6 [26.6–32.6] | 33.6 | 0.221 |

- With the base model the target Recall@5 ≥ 0.70 is **not met** on LookBench (street photo -> studio product
  photo with 6 361 distractors); even the annotated box gives 0.571, so the limit is the cross-domain
  embedding, not the detector. The sample was not tuned. Fine-tuning: see
  [Fine-tuning and final results](#fine-tuning-and-final-results-2-models--2-datasets).
- The two-step flow improves R@5 by +22.7 pp over the automatic item choice.
- Approximate search (HNSW) loses nothing measurable against exact search.
- Reproducibility: a repeated run of 100 queries gives 0.00% difference (requirement ±5%).
- API (100 requests, original photos up to 20 MP): one-step `/search` mean 447 ms, p95 645 ms;
  two-step total mean 471 ms (requirement ≤ 2 s).

Query-side retrieval options (`retrieval` in the settings, no model training), chosen on a dev split
(275 queries, 30% of target products) by `scripts/tune_retrieval.py` and reported on the test split
(611 queries), two-step flow:

| Step | R@1 | R@5 [95% CI] | R@10 |
|---|---|---|---|
| plain nearest neighbours | 36.0 | 55.8 [51.7–59.7] | 61.4 |
| + text fusion (w = 0.1, zero-shot category) | 36.3 | 56.0 [52.2–59.9] | 61.5 |
| category boost (0.01 / 0.01) | 35.7 | 55.6 [51.7–59.6] | 61.5 |
| alpha query expansion (top-3) | 30.3 | 54.5 [50.4–58.4] | 57.8 |

None of the options gives a significant gain (all differences are inside the confidence intervals),
so they stay disabled by default. The catalog category for the boost is predicted zero-shot for every
image (`import_catalog classify`; 61.5% agreement with annotations), because LookBench distractors have
no annotated category and boosting by annotations would artificially demote them. Aggregating several
images per product was not used for the same reason: distractors always have exactly one image.

Qdrant scale (`benchmark scale`, HNSW with Qdrant defaults, sequential queries, search only):

| Vectors | Filter | mean, ms | p95, ms | ANN recall@10 vs exact |
|---|---|---|---|---|
| 1M, real embeddings + noise | none | 9.1 | 9.2 | 1.000 |
| 1M, real embeddings + noise | category (100k match) | 6.7 | 8.1 | 1.000 |
| 1M, real embeddings + noise | category + color + price (14k match) | 8.7 | 10.6 | 0.910 (0.960 with `hnsw_ef` 256) |
| 200k, uniform random (worst case) | none | 6.5 | 7.0 | 0.296 (0.568 with `hnsw_ef` 256) |
| 200k, uniform random (worst case) | category | 6.2 | 6.9 | 0.944 (0.994 with `hnsw_ef` 256) |

At 1M vectors (d = 768) upload + indexing took ~11 min on the laptop (raw vectors 3.07 GB, estimated RAM ≈ 4.6 GB); search stays
around 10 ms, i.e. a negligible part of the ~0.45 s request. The "real embeddings + noise" vectors are
~100 noisy copies of each of the 9 391 catalog vectors, so their recall is optimistic; uniform random
vectors are the pessimistic bound.

## Fine-tuning and final results (2 models × 2 datasets)

The image encoder of Marqo-FashionSigLIP was fine-tuned on DeepFashion2 **train** consumer/shop pairs
(Kaggle GPU, [training/README.md](training/README.md)): last 4 ViT blocks + head, AdamW lr 1e-5, batch 128,
3 epochs (~14 min in total), symmetric contrastive (InfoNCE) loss, 5% of products held out. Both models are
then evaluated with the **full pipeline** (YOLOv8s-seg → cut-out → embedding → Qdrant) on two datasets
the model was not trained on:

- **DeepFashion2 validation**: catalog 18 029 shop products / 36 827 images (13 088 shop items without a
  consumer pair kept as distractors); 2 000 consumer queries, a seeded random sample of 12 377 (`--sample 2000`, seed 42).
- **LookBench RealStreetLook, test split**: 611 street-photo queries, catalog 7 267 products / 9 391 images
  (generalization test: different shops, photo style and categories, e.g. coats and shoes).

Two-step flow (the user picks the item), Recall by product, 95% bootstrap CI for R@5:

| Dataset | Model | R@1 | R@5 [95% CI] | R@10 | mAP@10 |
|---|---|---|---|---|---|
| DeepFashion2 | base | 33.4 | 51.3 [49.1–53.5] | 57.9 | 0.414 |
| DeepFashion2 | **fine-tuned** | **50.9** | **71.6** [69.7–73.6] | **76.3** | **0.598** |
| LookBench test | base | 36.0 | 55.6 [51.6–59.6] | 61.4 | 0.446 |
| LookBench test | **fine-tuned** | **38.6** | **62.4** [58.8–66.1] | **67.1** | **0.488** |

All modes, R@5 (base → fine-tuned):

| Mode | DeepFashion2 | LookBench test |
|---|---|---|
| auto (detector picks the item) | 45.0 → 61.5 | 32.2 → 37.0 |
| user_choice (two-step) | 51.3 → 71.6 | 55.6 → 62.4 |
| gt_box (annotated box, detector upper bound) | 52.1 → 72.5 | 58.3 → 65.0 |
| full_image (no detector) | 50.7 → 68.6 | 45.7 → 55.0 |

- **Requirement R@5 ≥ 0.70**: met on DeepFashion2 with the fine-tuned model (0.716; the lower CI bound
  0.697 touches the threshold), not met on LookBench (0.624), where the gain (+6.8 pp) shows that the
  model generalizes beyond DeepFashion2, but street photo → studio product photo remains harder.
- Per category (DeepFashion2, R@5): every category improves, e.g. dress 46.6 → 71.6, skirt 33.1 → 55.2,
  jacket 46.6 → 72.7; pants stay the weakest (30.6 → 43.3). On LookBench shoes drop 44.1 → 26.5 (n = 34):
  DeepFashion2 has no footwear, so fine-tuning narrows the model there.
- Held-out evaluation during training gave R@5 69.0 → 89.9. It is higher than above because it uses
  annotated cut-outs on both sides and a gallery of 921 products from the train split; the base model
  drops by the same amount (69.0 → 51.3), i.e. the difference is the harder benchmark, not the model.
- **Failed first attempt (kept as a documented experiment)**: the SigLIP sigmoid loss with the model's own
  temperature/bias collapsed the embedding space (held-out R@5 69.0 → 27.9 after one epoch, held-out loss
  ≈ 6 860). Marqo-FashionSigLIP has `logit_bias = 0` and `logit_scale ≈ 92` (trained with a softmax-type
  GCL loss), so every negative pair produces a huge loss. Switching to the symmetric contrastive loss fixed it.
- Latency of the query vector (detection + cut-out + embedding) is unchanged: median 0.38 s vs 0.35 s.

Cut-out quality (`scripts/cutout_quality.py`, 600 shop + 600 consumer items vs DeepFashion2 annotations):
the detector finds the annotated item (box IoU ≥ 0.5) on 95.5% of catalog photos (3.2% indexed as the
whole photo, 1.3% another item) and 96.5% of queries, with median mask IoU 0.90 / 0.93; in one-step mode
it picks another item in 19.5% of queries. The cut-out therefore costs ≈ 1 pp of R@5 (gt_box vs
user_choice); the main loss in one-step mode is the choice of the item, which the two-step flow removes.

```powershell
uv run python -m scripts.evaluate --split test --systems "fashionsiglip+yolov8s-df2" "fashionsiglip-ft-df2+yolov8s-df2" --out results/eval_lookbench_test
$env:CS_CATALOG__DATA_DIR = "data/deepfashion2"
uv run python -m scripts.evaluate --sample 2000 --collection-prefix df2_ --systems "fashionsiglip+yolov8s-df2" "fashionsiglip-ft-df2+yolov8s-df2" --out results/eval_df2
uv run python -m scripts.cutout_quality --n 600                # -> results/cutout_quality/
```

## Tests

```powershell
uv run pytest                 # unit + API tests (fake models, in-memory Qdrant)
uv run pytest -m integration  # indexing -> search with real models; needs Qdrant, weights, prepared data
```

## Configuration

All settings are in [config/settings.yaml](config/settings.yaml); any value can be overridden by
an environment variable `CS_<SECTION>__<KEY>`, e.g. `CS_DEVICE=cuda`, `CS_API__API_KEY=...`,
`CS_EMBEDDING__MODEL_NAME=hf-hub:Marqo/marqo-fashionCLIP`, `CS_QDRANT__COLLECTION=...`.
Changing the embedding model requires re-indexing into a new or re-created collection
(the vector size is taken from the model; a mismatch is reported, never silently ignored).

## Known limitations

- The default detector (`deepfashion2_yolov8s-seg.pt`) is trained on DeepFashion2 and has **no footwear
  class**; for shoes the full image is embedded. An alternative YOLOv8n-seg trained on Fashionpedia
  (with shoes) can be configured via `detector.weights_path`.
- On photos with several garments the one-step mode picks the most confident item, which is not
  necessarily the one the user wants — the two-step flow (`/detect` -> choose -> `/search`) solves this.
- The detection cache lives in the memory of a single API process (fine for the prototype).
- Socks, hats and jumpsuits are practically never found (R@5 ≈ 0); shoes 7% (no footwear class in the default detector).
- With Qdrant defaults a catalog under ~20k images is searched exactly (HNSW is built for larger segments only); see `qdrant.hnsw` in the settings.
