"""Build a demo folder from the CC0 photos of tools/fetch_commons.py, with flaws and near-duplicates added on purpose.

python tools/make_demo.py <commons dir> <demo dir>
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter


def main(src: Path, out: Path) -> None:
    rows = json.loads((src / "manifest.json").read_text("utf-8"))
    for n, r in enumerate(rows):
        folder = out / r["topic"]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / r["file"]
        shutil.copyfile(src / "img" / r["file"], path)
        if n % 8:
            continue
        with Image.open(path) as im:
            exif = im.getexif()
            rgb = im.convert("RGB")
        w, h = rgb.size
        variant = {
            "soft": rgb.filter(ImageFilter.GaussianBlur(5)),
            "dark": ImageEnhance.Brightness(rgb).enhance(0.22),
            "small": rgb.resize((w * 2 // 3, h * 2 // 3)),
            "crop": rgb.crop((w // 30, h // 30, w - w // 30, h - h // 30)),
        }
        names = [("soft", "small"), ("dark", "crop"), ("crop", "small")][n // 8 % 3]
        for name in names:
            variant[name].save(path.with_stem(f"{path.stem}_{name}"), quality=90, exif=exif)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
