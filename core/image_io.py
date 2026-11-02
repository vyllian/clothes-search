"""Validation and decoding of input images (JPEG/PNG only)."""

from __future__ import annotations

import io
import warnings

from PIL import Image, ImageOps

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class ImageValidationError(ValueError):
    """Raised when the input is not a valid, supported image."""


def detect_format(data: bytes) -> str | None:
    """Returns 'jpeg' / 'png' by magic bytes, or None for anything else."""
    if data.startswith(JPEG_MAGIC):
        return "jpeg"
    if data.startswith(PNG_MAGIC):
        return "png"
    return None


def load_image(data: bytes, max_bytes: int, max_pixels: int) -> Image.Image:
    """Validates raw bytes and decodes them into an RGB PIL image.

    Checks are done in order of cost: size, magic bytes, header (dimensions),
    then full decode. EXIF orientation is applied so smartphone photos are upright.
    """
    if not data:
        raise ImageValidationError("Empty file")
    if len(data) > max_bytes:
        raise ImageValidationError(f"File too large: {len(data)} bytes (max {max_bytes})")

    fmt = detect_format(data)
    if fmt is None:
        raise ImageValidationError("Unsupported format: only JPEG and PNG are accepted")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data))
            width, height = img.size
            if width * height > max_pixels:
                raise ImageValidationError(f"Image too large: {width}x{height} px (max {max_pixels} px)")
            img.load()
    except ImageValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        raise ImageValidationError(f"Image too large: {e}") from e
    except Exception as e:  # PIL raises many different types for corrupted data
        raise ImageValidationError(f"Corrupted or unreadable image: {e}") from e

    if img.format not in ("JPEG", "PNG"):
        raise ImageValidationError(f"Unsupported format: {img.format}")

    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = _to_rgb(img)
    return img


def _to_rgb(img: Image.Image) -> Image.Image:
    """Converts to RGB, compositing transparency onto white."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return img.convert("RGB")
