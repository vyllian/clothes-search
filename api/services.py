"""Service container: models, Qdrant access and caches shared by all requests."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

from qdrant_client import QdrantClient

from api.cache import DetectionCache
from core.config import Settings
from core.indexer import Indexer, create_client
from core.pipeline import VisionPipeline
from core.search import Searcher

logger = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    pipeline: VisionPipeline
    client: QdrantClient
    indexer: Indexer
    searcher: Searcher
    cache: DetectionCache
    # Ultralytics predictors and torch models are not safe for concurrent calls.
    model_lock: threading.Lock = field(default_factory=threading.Lock)
    _collection_ready: bool = False

    def ensure_collection(self) -> None:
        """Creates the collection on first use (Qdrant may be down when the API starts)."""
        if not self._collection_ready:
            self.indexer.ensure_collection(self.pipeline.dim)
            self._collection_ready = True


def build_services(settings: Settings, pipeline: VisionPipeline | None = None, client: QdrantClient | None = None) -> Services:
    pipeline = pipeline or VisionPipeline.from_settings(settings)
    client = client or create_client(settings)
    services = Services(
        settings=settings,
        pipeline=pipeline,
        client=client,
        indexer=Indexer(client, settings),
        searcher=Searcher(client, settings),
        cache=DetectionCache(settings.api.detection_cache_ttl_s, settings.api.detection_cache_max_items),
    )
    try:
        services.ensure_collection()
    except Exception as e:  # noqa: BLE001 - API must start even if Qdrant is down
        logger.warning("Qdrant not ready at startup (%s); will retry on first admin request", e)
    return services
