from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lightsift.embed import ColorEmbedder
from lightsift.library import Library
from lightsift.store import Store


def scene(seed: int, size: tuple[int, int] = (900, 600), texture: float = 12) -> Image.Image:
    """A made-up picture with hard edges, surface texture and its own colours, so no photo files are needed."""
    rng = np.random.default_rng(seed)
    a = np.zeros((size[1], size[0], 3), np.uint8) + rng.integers(60, 200, 3, dtype=np.uint8)
    for _ in range(60):
        x, y = rng.integers(0, size[0] - 40), rng.integers(0, size[1] - 40)
        w, h = rng.integers(20, 220, 2)
        a[y : y + h, x : x + w] = rng.integers(0, 235, 3)
    grain = rng.normal(0, texture, (size[1], size[0], 1)) if texture else 0
    return Image.fromarray(np.clip(a + grain, 0, 255).astype(np.uint8))


def save(im: Image.Image, path: Path, taken: str | None = None, gps: bool = False, **kw: object) -> Path:
    exif = Image.Exif()
    exif[0x0110] = "Test Camera"
    if taken:
        exif.get_ifd(0x8769)[0x9003] = taken
    if gps:
        exif.get_ifd(0x8825).update({1: "N", 2: (36.0, 48.0, 0.0), 3: "E", 4: (10.0, 10.0, 0.0)})
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, exif=exif, **({"quality": 92} | kw))
    return path


@pytest.fixture
def photos(tmp_path: Path) -> Path:
    d = tmp_path / "photos"
    save(scene(1), d / "a.jpg", "2026:03:01 10:00:00", gps=True)
    save(scene(1), d / "a_small.jpg", "2026:03:01 10:00:00", quality=60)
    save(scene(2), d / "b.jpg", "2026:03:01 11:00:00")
    save(scene(3), d / "sub" / "c.png", "2026:03:05 09:00:00")
    (d / "broken.jpg").write_bytes(b"this is not an image")
    (d / "notes.txt").write_text("ignored")
    return d


@pytest.fixture
def lib(tmp_path: Path):
    store = Store(tmp_path / "home" / "library.db")
    yield Library(store, ColorEmbedder(), workers=2)
    store.close()
