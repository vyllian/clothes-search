"""In-memory cache for the two-step search flow (POST /detect -> POST /search).

Stores the decoded photo and its detections (with masks) under a random `image_id`, so that
step 2 neither re-uploads the photo nor re-runs the detector. Bounded by size and TTL;
lives in a single API process (enough for the prototype, would be Redis in production).
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from PIL import Image

from core.detector import Detection


@dataclass
class CachedImage:
    image: Image.Image
    detections: list[Detection]
    created: float


class DetectionCache:
    def __init__(self, ttl_s: float, max_items: int, clock=time.monotonic):
        self.ttl_s = ttl_s
        self.max_items = max_items
        self._clock = clock
        self._items: OrderedDict[str, CachedImage] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, image: Image.Image, detections: list[Detection]) -> str:
        image_id = secrets.token_urlsafe(16)
        with self._lock:
            self._evict()
            self._items[image_id] = CachedImage(image, detections, self._clock())
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
        return image_id

    def get(self, image_id: str) -> CachedImage | None:
        with self._lock:
            self._evict()
            entry = self._items.get(image_id)
            if entry is not None:
                self._items.move_to_end(image_id)
            return entry

    def __len__(self) -> int:
        with self._lock:
            self._evict()
            return len(self._items)

    def _evict(self) -> None:
        now = self._clock()
        expired = [k for k, v in self._items.items() if now - v.created > self.ttl_s]
        for k in expired:
            del self._items[k]
