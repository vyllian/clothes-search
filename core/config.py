"""Application configuration: YAML file + environment variable overrides."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "config" / "settings.yaml"

FieldType = Literal["keyword", "float", "integer", "bool"]


class DetectorSettings(BaseModel):
    enabled: bool = True
    weights_path: str = "models/deepfashion2_yolov8s-seg.pt"
    conf_threshold: float = Field(0.35, ge=0.0, le=1.0)
    iou_threshold: float = Field(0.5, ge=0.0, le=1.0)
    image_size: int = 640
    selection_policy: Literal["max_confidence", "largest_area"] = "max_confidence"
    background_color: tuple[int, int, int] = (255, 255, 255)
    crop_padding: float = Field(0.05, ge=0.0, le=1.0)
    pad_to_square: bool = True


class EmbeddingSettings(BaseModel):
    model_name: str = "hf-hub:Marqo/marqo-fashionSigLIP"
    pretrained: str | None = None
    # Image encoder weights from training/train_df2.py (best_visual.pt); null = pretrained model.
    finetuned_weights: str | None = None
    batch_size: int = Field(16, ge=1)


class HnswSettings(BaseModel):
    m: int | None = None
    ef_construct: int | None = None
    search_ef: int | None = None
    # Segments smaller than this (KB of vectors) are searched by full scan (Qdrant default 10000).
    full_scan_threshold_kb: int | None = None
    # HNSW is built for segments larger than this (KB of vectors) (Qdrant default 20000).
    indexing_threshold_kb: int | None = None


class QdrantSettings(BaseModel):
    url: str = "http://localhost:6333"
    api_key: str | None = None
    collection: str = "products"
    timeout_s: int = 10
    hnsw: HnswSettings = HnswSettings()


class SearchSettings(BaseModel):
    default_k: int = Field(10, ge=1)
    max_k: int = Field(100, ge=1)
    # Points fetched per requested product (a product may have several images); doubled if needed.
    oversampling: int = Field(5, ge=1)
    # Hide a product whose best image is a (near-)copy of a higher-ranked product's image: cosine
    # similarity of the two image vectors >= this value (catalog duplicates under different ids).
    # None disables (the evaluation always disables it to keep the dataset's own product ids).
    collapse_duplicates: float | None = Field(0.995, gt=0, le=1)
    filter_fields: dict[str, FieldType] = Field(
        default_factory=lambda: {"category": "keyword", "color": "keyword", "brand": "keyword", "price": "float"}
    )


class RetrievalSettings(BaseModel):
    """Query-side improvements on top of plain nearest-neighbour search (no model training)."""

    # Category of the query item: from the detector class, by zero-shot classification of the
    # query vector, or none (disables category boost and text fusion).
    query_category_source: Literal["detector", "zero_shot", "none"] = "detector"
    # Query vector = normalize(image + w * text("a photo of a <category>")); 0 disables.
    text_fusion_weight: float = Field(0.0, ge=0)
    # Score bonus for results whose predicted category equals / shares the body-zone group
    # with the query category (re-ranking of a candidate pool); 0 disables.
    category_boost: float = Field(0.0, ge=0)
    group_boost: float = Field(0.0, ge=0)
    rerank_pool: int = Field(100, ge=1)
    # Catalog payload field compared with the query category (filled by zero-shot classification
    # for every catalog image, so labeled and unlabeled products are treated the same way).
    catalog_category_field: str = "predicted_category"
    # Alpha query expansion: q' = normalize(q + sum_i s_i^alpha * v_i) over the top-n products,
    # then a second search; 0 disables.
    query_expansion_top_n: int = Field(0, ge=0)
    query_expansion_alpha: float = Field(3.0, ge=0)


class ApiSettings(BaseModel):
    api_key: str = ""
    max_file_size_mb: float = Field(10, gt=0)
    max_image_pixels: int = Field(40_000_000, gt=0)
    # Uploaded photos are downscaled to this longer side before processing; boxes returned by the
    # API refer to the processed image (`image_size` in POST /detect).
    max_image_side: int = Field(1600, ge=224)
    max_images_per_product: int = Field(10, ge=1)
    # Two-step flow (/detect -> /search): uploaded photo + detections kept in memory.
    detection_cache_ttl_s: int = Field(600, ge=1)
    detection_cache_max_items: int = Field(256, ge=1)
    thumbnail_size: int = Field(160, ge=16)

    @property
    def max_file_bytes(self) -> int:
        return int(self.max_file_size_mb * 1024 * 1024)


class CatalogSettings(BaseModel):
    data_dir: str = "data"
    seed: int = 42
    excluded_categories: list[str] = Field(default_factory=list)


class LoggingSettings(BaseModel):
    level: str = "INFO"


class _YamlSource(PydanticBaseSettingsSource):
    """Reads the YAML config file (lowest priority after defaults)."""

    def __init__(self, settings_cls: type[BaseSettings], path: Path):
        super().__init__(settings_cls)
        self._data: dict[str, Any] = {}
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                self._data = yaml.safe_load(f) or {}

    def get_field_value(self, field, field_name):  # pragma: no cover - not used
        return self._data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return self._data


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CS_", env_nested_delimiter="__", extra="ignore")

    device: str = "auto"
    detector: DetectorSettings = DetectorSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    qdrant: QdrantSettings = QdrantSettings()
    search: SearchSettings = SearchSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    api: ApiSettings = ApiSettings()
    catalog: CatalogSettings = CatalogSettings()
    logging: LoggingSettings = LoggingSettings()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        config_file = Path(os.environ.get("CS_CONFIG_FILE", DEFAULT_CONFIG_FILE))
        # Priority: explicit init args > env vars > YAML > defaults.
        return init_settings, env_settings, _YamlSource(settings_cls, config_file)

    def resolve_path(self, path: str) -> Path:
        """Resolves a path from config relative to the project root."""
        p = Path(path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
