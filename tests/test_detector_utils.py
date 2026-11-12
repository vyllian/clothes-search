import numpy as np
import pytest
from PIL import Image

from core.detector import Detection, box_iou, clip_box, extract_item, match_detection, pad_square, select_detection


def make_image(w=100, h=80, color=(10, 20, 30)):
    return Image.new("RGB", (w, h), color)


def test_extract_item_fills_background_outside_mask():
    img = make_image()
    mask = np.zeros((80, 100), dtype=bool)
    mask[20:40, 30:50] = True
    out = extract_item(img, (20, 10, 60, 50), mask, background_color=(255, 255, 255), padding=0, pad_to_square=False)
    arr = np.asarray(out)
    assert out.size == (40, 40)
    # inside mask: original color; outside: background
    assert tuple(arr[15, 15]) == (10, 20, 30)  # (y=25, x=35) in original
    assert tuple(arr[0, 0]) == (255, 255, 255)


def test_extract_item_without_mask_is_plain_crop():
    out = extract_item(make_image(), (10, 10, 30, 20), None, padding=0, pad_to_square=False)
    assert out.size == (20, 10)
    assert np.all(np.asarray(out) == (10, 20, 30))


def test_extract_item_padding_is_clipped_to_image():
    out = extract_item(make_image(), (0, 0, 100, 80), None, padding=0.5, pad_to_square=False)
    assert out.size == (100, 80)


def test_extract_item_pad_to_square():
    out = extract_item(make_image(), (10, 10, 30, 70), None, padding=0, pad_to_square=True, background_color=(0, 255, 0))
    assert out.size == (60, 60)
    assert out.getpixel((0, 30)) == (0, 255, 0)
    assert out.getpixel((30, 30)) == (10, 20, 30)


def test_extract_item_rejects_wrong_mask_shape():
    with pytest.raises(ValueError, match="Mask shape"):
        extract_item(make_image(), (0, 0, 10, 10), np.ones((10, 10), dtype=bool))


def test_extract_item_empty_mask_falls_back_to_crop():
    out = extract_item(make_image(), (0, 0, 10, 10), np.zeros((80, 100), dtype=bool), padding=0, pad_to_square=False)
    assert np.all(np.asarray(out) == (10, 20, 30))


def test_pad_square_noop_for_square():
    img = make_image(50, 50)
    assert pad_square(img, (0, 0, 0)) is img


def test_clip_box_orders_and_clips():
    assert clip_box((120, 90, -5, -3), 100, 80) == (0, 0, 100, 80)


def test_box_iou():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (10, 10, 20, 20)) == 0.0
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def _det(box, conf, mask_pixels=None):
    mask = None
    if mask_pixels is not None:
        mask = np.zeros((10, 10), dtype=bool)
        mask.flat[:mask_pixels] = True
    return Detection(box=box, confidence=conf, class_id=0, class_name="x", mask=mask)


def test_select_detection_policies():
    small_confident = _det((0, 0, 2, 2), 0.9, mask_pixels=4)
    large_unsure = _det((0, 0, 9, 9), 0.4, mask_pixels=80)
    dets = [large_unsure, small_confident]
    assert select_detection(dets, "max_confidence") is small_confident
    assert select_detection(dets, "largest_area") is large_unsure
    assert select_detection([], "max_confidence") is None


def _cls_det(class_name, conf):
    return Detection(box=(0, 0, 5, 5), confidence=conf, class_id=0, class_name=class_name)


def test_select_detection_with_category_hint():
    trousers, shirt, outwear = _cls_det("trousers", 0.9), _cls_det("long_sleeved_shirt", 0.5), _cls_det("long_sleeved_outwear", 0.6)
    dets = [trousers, shirt, outwear]
    assert select_detection(dets, "max_confidence") is trousers
    assert select_detection(dets, "max_confidence", "blouse") is outwear  # same body zone, most confident
    assert select_detection(dets, "max_confidence", "shirt") is shirt  # exact category wins
    assert select_detection(dets, "max_confidence", "jacket") is outwear
    assert select_detection(dets, "max_confidence", "shoes") is None  # nothing compatible


def test_match_detection_requires_overlap():
    a, b = _det((0, 0, 10, 10), 0.9), _det((50, 50, 90, 90), 0.5)
    assert match_detection([a, b], (52, 50, 90, 92)) is b
    assert match_detection([a, b], (200, 200, 210, 210)) is None


def test_category_prompt_articles():
    from core.categories import ZERO_SHOT_LABELS, category_prompt

    assert category_prompt("coat") == "a photo of a coat"
    assert category_prompt("pants") == "a photo of pants"
    assert category_prompt("umbrella") == "a photo of an umbrella"
    assert "other" not in ZERO_SHOT_LABELS and len(set(ZERO_SHOT_LABELS)) == len(ZERO_SHOT_LABELS)
