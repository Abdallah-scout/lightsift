"""Read-only image decoding and metadata.

Originals are only ever opened for reading. Camera RAW files are not developed: the JPEG preview that the
camera stored inside the file is used, which is fast and shows the photographer's in-camera rendering.
GPS coordinates are never returned, only the fact that a file contains them.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

ANALYSIS_SIZE = 1024  # long side in pixels; every threshold in quality.py is defined at this scale

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
RAW_EXTENSIONS = {".cr2", ".cr3", ".nef", ".arw", ".raf", ".rw2", ".orf", ".dng"}

_EXIF_IFD, _GPS_IFD = 0x8769, 0x8825


class UnreadableImage(Exception):
    """The file is not an image we can decode."""


@dataclass
class Photo:
    rgb: np.ndarray  # uint8 HxWx3, upright, long side <= ANALYSIS_SIZE
    width: int  # original size, upright
    height: int
    sha256: str
    meta: dict[str, Any] = field(default_factory=dict)


def _raw_preview(data: bytes) -> bytes:
    try:
        import rawpy
    except ImportError as e:
        raise UnreadableImage("RAW support is not installed: pip install lightsift[raw]") from e
    try:
        with rawpy.imread(io.BytesIO(data)) as raw:
            thumb = raw.extract_thumb()
    except (rawpy.LibRawError, ValueError) as e:
        raise UnreadableImage(f"no usable preview in RAW file: {e}") from e
    if thumb.format != rawpy.ThumbFormat.JPEG:
        raise UnreadableImage("RAW file has no JPEG preview")
    return bytes(thumb.data)


def _number(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return f if np.isfinite(f) else None


def read_meta(im: Image.Image) -> dict[str, Any]:
    exif = im.getexif()
    sub = exif.get_ifd(_EXIF_IFD)

    def text(v: Any) -> str | None:
        s = v.decode("utf-8", "ignore") if isinstance(v, bytes) else str(v) if v is not None else ""
        return s.replace("\x00", "").strip() or None

    taken = None
    raw_date = text(sub.get(0x9003) or exif.get(0x0132))
    if raw_date:
        try:
            taken = datetime.strptime(raw_date[:19], "%Y:%m:%d %H:%M:%S").isoformat()
        except ValueError:
            taken = None
    iso = sub.get(0x8827)
    return {
        "camera": text(exif.get(0x0110)),
        "lens": text(sub.get(0xA434)),
        "taken_at": taken,
        "iso": _number(iso[0] if isinstance(iso, tuple) and iso else iso),
        "shutter": _number(sub.get(0x829A)),
        "aperture": _number(sub.get(0x829D)),
        "focal": _number(sub.get(0x920A)),
        "has_gps": bool(exif.get_ifd(_GPS_IFD)),
    }


def load(path: Path, size: int = ANALYSIS_SIZE) -> Photo:
    with open(path, "rb") as fh:
        data = fh.read()
    digest = hashlib.sha256(data).hexdigest()
    if path.suffix.lower() in RAW_EXTENSIONS:
        data = _raw_preview(data)
    try:
        with Image.open(io.BytesIO(data)) as im:
            meta = read_meta(im)
            width, height = im.size
            if im.getexif().get(0x0112, 1) in (5, 6, 7, 8):
                width, height = height, width
            if im.format in ("JPEG", "MPO"):
                im.draft("RGB", (size, size))  # decode at reduced scale; never below `size`
            upright = ImageOps.exif_transpose(im)
            if upright.mode.startswith("I;16"):  # 16-bit greyscale: convert() would clip instead of scaling
                upright = Image.fromarray((np.asarray(upright) >> 8).astype(np.uint8))
            rgb_im = upright.convert("RGB")
            rgb_im.thumbnail((size, size), Image.Resampling.LANCZOS)
            rgb = np.asarray(rgb_im, dtype=np.uint8).copy()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise UnreadableImage(str(e)) from e
    if min(rgb.shape[:2]) < 32:
        raise UnreadableImage("image is too small to analyse")
    return Photo(rgb=rgb, width=width, height=height, sha256=digest, meta=meta)
