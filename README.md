# clothes-search

Prototype of visual clothing search for online stores based on multimodal embeddings
(master's thesis prototype). A user photo is segmented with YOLOv8-seg, the item is cut out
with background removal, embedded with Marqo-FashionSigLIP, and matched against the
catalog in Qdrant (HNSW, dot product on L2-normalized vectors) with optional metadata filters.
The store is simulated: the catalog is built from the public LookBench dataset.

> Status: stages 1–5 done (pipeline, catalog import, filtered search, REST API). Evaluation (stage 6) — in progress.

## Layout

```
api/        REST API (FastAPI): routes, validation, errors, API-key security, detection cache
core/       config, image_io, categories, detector, embedder, pipeline, catalog, ingest, indexer, search, lookbench
scripts/    import_catalog (evaluate, benchmark – stage 6)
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
