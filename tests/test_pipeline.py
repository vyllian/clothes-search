"""Pipeline orchestration tests with fake detector/embedder (no model weights needed)."""

import numpy as np
from PIL import Image

from core.config import Settings
from core.detector import Detection
from core.embedder import l2_normalize
from core.pipeline import VisionPipeline


class FakeEmbedder:
    dim = 4

    def __init__(self):
        self.seen_sizes = []

    def embed(self, images):
        self.seen_sizes.extend(img.size for img in images)
        return l2_normalize(np.array([[img.size[0], img.size[1], 1.0, 0.0] for img in images]))

    def embed_one(self, image):
        return self.embed([image])[0]


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image):
        return list(self.detections)


def det(box, conf, shape=(100, 200)):
    mask = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = True
    return Detection(box=box, confidence=conf, class_id=1, class_name="jacket", mask=mask)


def make_pipeline(detections):
    settings = Settings(detector={"pad_to_square": False, "crop_padding": 0.0})
    return VisionPipeline(FakeEmbedder(), FakeDetector(detections), settings)


IMAGE = Image.new("RGB", (200, 100), (50, 50, 50))


def test_no_detection_falls_back_to_full_image():
    p = make_pipeline([])
    res = p.process(IMAGE)
    assert res.detection.found is False
    assert res.detection.used_box is None
    assert p.embedder.seen_sizes == [(200, 100)]
    assert np.isclose(np.linalg.norm(res.vector), 1.0)


def test_multiple_detections_use_most_confident_and_return_all_boxes():
    p = make_pipeline([det((0, 0, 20, 10), 0.4), det((100, 50, 140, 90), 0.8)])
    res = p.process(IMAGE)
    assert res.detection.found is True
    assert len(res.detection.boxes) == 2
    assert res.detection.used_box == [100.0, 50.0, 140.0, 90.0]
    assert p.embedder.seen_sizes == [(40, 40)]
    assert {"detection", "extraction", "embedding"} <= res.timings.keys()


def test_client_box_overrides_default_choice():
    p = make_pipeline([det((0, 0, 20, 10), 0.4), det((100, 50, 140, 90), 0.8)])
    res = p.process(IMAGE, box=(0, 0, 21, 10))
    assert res.detection.used_box == [0.0, 0.0, 20.0, 10.0]


def test_client_box_without_matching_detection_is_cropped():
    p = make_pipeline([])
    res = p.process(IMAGE, box=(10, 10, 60, 30))
    assert res.detection.found is False
    assert res.detection.used_box == [10.0, 10.0, 60.0, 30.0]
    assert p.embedder.seen_sizes == [(50, 20)]


def test_detector_can_be_bypassed_for_full_image_baseline():
    p = make_pipeline([det((100, 50, 140, 90), 0.8)])
    res = p.process(IMAGE, use_detector=False)
    assert res.detection.found is False
    assert p.embedder.seen_sizes == [(200, 100)]


def test_category_hint_selects_compatible_item():
    trousers = det((0, 0, 20, 10), 0.9)
    trousers.class_name = "trousers"
    shirt = det((100, 50, 140, 90), 0.5)
    shirt.class_name = "long_sleeved_shirt"
    p = make_pipeline([trousers, shirt])
    res = p.process(IMAGE, category_hint="blouse")
    assert res.detection.used_class == "long_sleeved_shirt"
    assert res.detection.category_hint_matched is True


def test_category_hint_without_compatible_item_uses_full_image():
    trousers = det((0, 0, 20, 10), 0.9)
    trousers.class_name = "trousers"
    p = make_pipeline([trousers])
    res = p.process(IMAGE, category_hint="shoes")
    assert res.detection.found is True
    assert res.detection.used_box is None
    assert res.detection.category_hint_matched is False
    assert p.embedder.seen_sizes == [(200, 100)]


def test_batch_matches_single_processing():
    p = make_pipeline([det((100, 50, 140, 90), 0.8)])
    single = p.process(IMAGE).vector
    batch = p.process_batch([IMAGE, IMAGE])
    assert len(batch) == 2
    assert np.allclose(batch[0].vector, single)


def test_out_of_scope_detections_are_dropped():
    bag = det((100, 50, 140, 90), 0.99)
    bag.class_name = "bag, wallet"
    coat = det((0, 0, 20, 10), 0.4)
    p = make_pipeline([bag, coat])
    res = p.process(IMAGE)
    assert res.detection.classes == ["jacket"]
    assert res.detection.used_box == [0.0, 0.0, 20.0, 10.0]


class _TextEmbedder:
    """Fake embedder with a text encoder: 'coat' prompts -> x axis, everything else -> y axis."""

    dim = 3

    def embed_text(self, texts):
        return np.stack([np.array([1.0, 0, 0]) if "coat" in t else np.array([0, 1.0, 0]) for t in texts]).astype(np.float32)


def test_query_vector_text_fusion_and_category():
    from core.config import Settings
    from core.pipeline import VisionPipeline

    vec = np.array([0, 0, 1.0], dtype=np.float32)
    off = VisionPipeline(_TextEmbedder(), None, Settings())
    out, cat = off.query_vector(vec, "long_sleeved_outwear")
    assert cat == "jacket" and np.allclose(out, vec)

    p = VisionPipeline(_TextEmbedder(), None, Settings(retrieval={"text_fusion_weight": 1.0}))
    out, cat = p.query_vector(vec, "coat")
    assert cat == "coat" and np.allclose(out, np.array([1, 0, 1]) / np.sqrt(2))
    assert np.isclose(np.linalg.norm(out), 1.0)
    out, cat = p.query_vector(vec, None)  # no detected item -> no category, no fusion
    assert cat is None and np.allclose(out, vec)

    z = VisionPipeline(_TextEmbedder(), None, Settings(retrieval={"query_category_source": "zero_shot"}))
    assert z.query_vector(np.array([1.0, 0, 0], dtype=np.float32), None)[1] == "coat"


def test_classify_without_text_encoder_returns_none():
    from core.config import Settings
    from core.pipeline import VisionPipeline

    class NoText:
        dim = 3

    assert VisionPipeline(NoText(), None, Settings()).classify(np.zeros((2, 3))) == [None, None]
