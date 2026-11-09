import io

import pytest
from PIL import Image

from core.image_io import ImageValidationError, detect_format, load_image

MAX_BYTES = 1_000_000
MAX_PIXELS = 4_000_000


def encode(img: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_accepts_jpeg_and_png(fmt):
    data = encode(Image.new("RGB", (64, 48), (200, 10, 10)), fmt)
    img = load_image(data, MAX_BYTES, MAX_PIXELS)
    assert img.mode == "RGB"
    assert img.size == (64, 48)


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "WEBP"])
def test_rejects_other_formats(fmt):
    data = encode(Image.new("RGB", (16, 16)), fmt)
    with pytest.raises(ImageValidationError, match="Unsupported format"):
        load_image(data, MAX_BYTES, MAX_PIXELS)


def test_rejects_empty_file():
    with pytest.raises(ImageValidationError, match="Empty"):
        load_image(b"", MAX_BYTES, MAX_PIXELS)


def test_rejects_file_over_size_limit():
    data = encode(Image.new("RGB", (64, 64)), "PNG")
    with pytest.raises(ImageValidationError, match="too large"):
        load_image(data, max_bytes=len(data) - 1, max_pixels=MAX_PIXELS)


def test_rejects_image_over_pixel_limit():
    data = encode(Image.new("RGB", (300, 300)), "PNG")
    with pytest.raises(ImageValidationError, match="too large"):
        load_image(data, MAX_BYTES, max_pixels=300 * 300 - 1)


def test_rejects_truncated_jpeg():
    data = encode(Image.new("RGB", (128, 128), (1, 2, 3)), "JPEG")
    with pytest.raises(ImageValidationError, match="Corrupted"):
        load_image(data[: len(data) // 3], MAX_BYTES, MAX_PIXELS)


def test_rejects_garbage_with_valid_magic():
    with pytest.raises(ImageValidationError, match="Corrupted"):
        load_image(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100, MAX_BYTES, MAX_PIXELS)


def test_magic_bytes_win_over_extension():
    assert detect_format(b"GIF89a....") is None
    assert detect_format(b"\xff\xd8\xff\xe0rest") == "jpeg"


def test_rgba_png_composited_on_white():
    img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    out = load_image(encode(img, "PNG"), MAX_BYTES, MAX_PIXELS)
    assert out.mode == "RGB"
    assert out.getpixel((5, 5)) == (255, 255, 255)


def test_exif_orientation_applied():
    img = Image.new("RGB", (40, 20))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW
    out = load_image(encode(img, "JPEG", exif=exif), MAX_BYTES, MAX_PIXELS)
    assert out.size == (20, 40)


def test_limit_size_downscales_long_side_only_when_needed():
    from core.image_io import limit_size

    big = Image.new("RGB", (4000, 3000))
    out = limit_size(big, 1600)
    assert out.size == (1600, 1200)
    small = Image.new("RGB", (800, 600))
    assert limit_size(small, 1600) is small


def test_large_jpeg_decoded_with_size_limit():
    data = encode(Image.new("RGB", (3000, 2000), (10, 200, 10)), "JPEG")
    out = load_image(data, max_bytes=10_000_000, max_pixels=MAX_PIXELS * 10, max_side=800)
    assert max(out.size) == 800
    assert out.size == (800, 533)
