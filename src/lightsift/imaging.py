"""Read-only image decoding and metadata.

Originals are only ever opened for reading. For camera RAW files the JPEG preview that the camera stored
inside the file is used, which is fast and shows the photographer's in-camera rendering. Only when there is no
preview large enough to judge is the RAW data developed, at half size.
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
from PIL import Image, ImageOps, UnidentifiedImageError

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


@dataclass
class _Raw:
    source: bytes  # JPEG stored by the camera, or the RAW file itself; holds the metadata
    size: tuple[int, int]  # of the photo itself, upright; the preview is often smaller
    lens: str | None
    developed: np.ndarray | None  # only when there is no preview good enough to judge


def _read_raw(data: bytes, size: int) -> _Raw:
    try:
        import rawpy
    except ImportError as e:
        raise UnreadableImage("RAW support is not installed: pip install lightsift[raw]") from e
    try:
        with rawpy.imread(io.BytesIO(data)) as raw:
            s = raw.sizes
            w, h = (s.crop_width, s.crop_height) if s.crop_width and s.crop_height else (s.width, s.height)
            lens = getattr(getattr(raw, "lens", None), "model", None)
            source, longest = data, 0
            try:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    preview = bytes(thumb.data)
                    with Image.open(io.BytesIO(preview)) as im:
                        source, longest = preview, max(im.size)
            except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
                pass
            # Some phone DNGs hold a 160 px thumbnail or nothing. Sharpness measured on that would be meaningless.
            small = longest < min(size, ANALYSIS_SIZE)
            developed = raw.postprocess(half_size=True, use_camera_wb=True) if small else None
    except (rawpy.LibRawError, ValueError, OSError) as e:
        reason = e.args[0] if e.args else e
        reason = reason.decode("utf-8", "replace") if isinstance(reason, bytes) else reason
        raise UnreadableImage(f"cannot read RAW file: {reason}") from e
    return _Raw(source, (h, w) if s.flip in (5, 6) else (w, h), lens or None, developed)


def _number(v: Any) -> float | None:
    """A positive number or None: cameras write 0 for what they do not know, such as the aperture of a manual lens."""
    try:
        f = float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return f if np.isfinite(f) and f > 0 else None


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
    make, camera = text(exif.get(0x010F)), text(exif.get(0x0110))
    if make and camera:  # JPEGs say "Canon EOS 90D", RAW previews say "EOS 90D"; it is one camera
        brand = make.split()[0]
        if camera.lower().startswith(brand.lower() + " "):
            camera = camera[len(brand) :].strip()
    return {
        "camera": camera,
        "lens": text(sub.get(0xA434)),
        "taken_at": taken,
        "iso": _number(iso[0] if isinstance(iso, tuple) and iso else iso),
        "shutter": _number(sub.get(0x829A)),
        "aperture": _number(sub.get(0x829D)),
        "focal": _number(sub.get(0x920A)),
        "has_gps": bool(exif.get_ifd(_GPS_IFD)),
    }


def _pillow_can_open(data: bytes) -> bool:
    try:
        with Image.open(io.BytesIO(data)):
            return True
    except (OSError, ValueError, SyntaxError):
        return False


def _without_metadata(raw: _Raw, developed: np.ndarray, digest: str, size: int) -> Photo:
    """The picture could be developed but its header is not readable. `has_gps` is unknown then, not False."""
    im = Image.fromarray(developed)
    im.thumbnail((size, size), Image.Resampling.LANCZOS)
    return Photo(np.asarray(im).copy(), *raw.size, digest, {"lens": raw.lens, "has_gps": None})


def load(path: Path, size: int = ANALYSIS_SIZE) -> Photo:
    with open(path, "rb") as fh:
        data = fh.read()
    digest = hashlib.sha256(data).hexdigest()
    raw = _read_raw(data, size) if path.suffix.lower() in RAW_EXTENSIONS else None
    if raw:
        data = raw.source
        if raw.developed is not None and not _pillow_can_open(data):
            return _without_metadata(raw, raw.developed, digest, size)
    try:
        with Image.open(io.BytesIO(data)) as im:
            meta = read_meta(im)
            width, height = im.size
            if im.getexif().get(0x0112, 1) in (5, 6, 7, 8):
                width, height = height, width
            if raw:
                meta["lens"] = meta["lens"] or raw.lens
                if max(raw.size) > max(width, height):
                    width, height = raw.size
            if raw and raw.developed is not None:
                upright = Image.fromarray(raw.developed)  # LibRaw has already turned it
            else:
                if im.format in ("JPEG", "MPO"):
                    im.draft("RGB", (size, size))  # decode at reduced scale; never below `size`
                upright = ImageOps.exif_transpose(im)
            if upright.mode.startswith("I;16"):  # 16-bit greyscale: convert() would clip instead of scaling
                upright = Image.fromarray((np.asarray(upright) >> 8).astype(np.uint8))
            rgb_im = upright.convert("RGB")
            rgb_im.thumbnail((size, size), Image.Resampling.LANCZOS)
            rgb = np.asarray(rgb_im, dtype=np.uint8).copy()
    except UnidentifiedImageError as e:
        raise UnreadableImage("not an image format LightSift can read") from e
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise UnreadableImage(str(e)) from e
    if min(rgb.shape[:2]) < 32:
        raise UnreadableImage("image is too small to analyse")
    return Photo(rgb=rgb, width=width, height=height, sha256=digest, meta=meta)
