# clothes-search

Prototype of visual clothing search for online stores based on multimodal embeddings
(master's thesis prototype). A user photo is segmented with YOLOv8-seg, the item is cut out
with background removal, embedded with Marqo-FashionSigLIP, and matched against the
catalog in Qdrant (HNSW, dot product on L2-normalized vectors) with optional metadata filters.
The store is simulated: the catalog is built from the public LookBench dataset.

> Status: stages 1–6 done (pipeline, catalog import, filtered search, REST API, evaluation and benchmarks).
> Web UI (PoC) — done: http://localhost:8000/ui/ (see [Web UI](#web-ui-poc)).

## Layout

```
api/        REST API (FastAPI): routes, validation, errors, API-key security, detection cache
web/        web UI (PoC): static page served by the API at /ui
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

A single static page (`web/`, plain HTML/CSS/JS, no build step) served by the same API process:

```powershell
uv run uvicorn api.main:app --port 8000
# open http://localhost:8000/  (redirects to /ui/)
```

Flow: upload a photo (file picker, drag and drop or Ctrl+V) → `POST /detect` draws the detected items
on the photo and lists them in a dropdown (plus "whole photo") → choose an item (dropdown, box or
thumbnail) and optional filters (category, brand, colors, price range, number of results) →
`POST /search` shows the products with their image, category, color, brand, price, similarity and
the time per stage. Filter values come from `GET /filters`, so the page works with any collection
(e.g. `CS_QDRANT__COLLECTION=df2_products` together with `CS_CATALOG__DATA_DIR=data/deepfashion2`,
or the fine-tuned model via `CS_EMBEDDING__FINETUNED_WEIGHTS`). An expired `image_id` is detected again
transparently. The page uses only public endpoints; the admin API is not exposed in the UI.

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

- The target Recall@5 ≥ 0.70 is **not met** on LookBench (street photo -> studio product photo with
  6 361 distractors); even the annotated box gives 0.571, so the limit is the cross-domain embedding,
  not the detector. The sample was not tuned.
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
