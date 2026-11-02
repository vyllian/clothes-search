# clothes-search

Prototype of visual clothing search for online stores based on multimodal embeddings
(master's thesis prototype). A user photo is segmented with YOLOv8-seg, the item is cut out
with background removal, embedded with Marqo-FashionSigLIP, and matched against the
catalog in Qdrant (HNSW, dot product on L2-normalized vectors) with optional metadata filters.

> Status: stages 1–2 (skeleton, config, detection + embedding). API, indexing, evaluation — in progress.

## Layout

```
api/        REST API (FastAPI)                         – stage 5
core/       config, image_io, detector, embedder, pipeline, search, indexer
scripts/    import_catalog, evaluate, benchmark        – stages 3, 6
tests/      unit and integration tests
config/     settings.yaml (overridable via CS_* env vars)
models/     model weights (git-ignored)
data/       datasets and splits (git-ignored)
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
4. Download detector weights into `models/` (see [models/README.md](models/README.md)).
5. Start Qdrant:
   ```powershell
   docker compose up -d qdrant
   ```

## Tests

```powershell
uv run pytest                 # unit tests (no models needed)
uv run pytest -m integration  # needs Qdrant + weights
```

## Configuration

All settings are in [config/settings.yaml](config/settings.yaml); any value can be overridden by
an environment variable `CS_<SECTION>__<KEY>`, e.g. `CS_DEVICE=cuda`, `CS_API__API_KEY=...`,
`CS_EMBEDDING__MODEL_NAME=hf-hub:Marqo/marqo-fashionCLIP`.

## Known limitations

- The detector (`deepfashion2_yolov8s-seg.pt`) is trained on DeepFashion2 and has **no footwear class**.
  For shoes the detector usually finds nothing and the full image is embedded (`detection.found = false`).
