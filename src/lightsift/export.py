"""Exports: CSV, JSON and contact sheets. Everything is written to a new file that the user chooses."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FIELDS = ("path", "mark", "flags", "suggested", "dup_group", "shoot", "category", "taken_at", "camera", "lens", "iso",
          "shutter", "aperture", "focal", "width", "height", "sha256", "focus", "clip_high", "value_p75")  # fmt: skip


def _flat(p: dict[str, Any]) -> dict[str, Any]:
    row = {**p, **p["measures"], "flags": " ".join(p["flags"])}
    return {k: row.get(k) for k in FIELDS}


def _safe_cell(v: Any) -> Any:
    """A file name such as '=cmd()' must not run as a formula when the CSV is opened in a spreadsheet."""
    return "'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" and v else v


def to_csv(photos: list[dict[str, Any]]) -> str:
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, FIELDS)
    w.writeheader()
    w.writerows({k: _safe_cell(v) for k, v in _flat(p).items()} for p in photos)
    return out.getvalue()


def to_json(photos: list[dict[str, Any]]) -> str:
    return json.dumps([_flat(p) for p in photos], indent=1, ensure_ascii=False)


def contact_sheet(
    photos: list[dict[str, Any]], read: Callable[[Path], np.ndarray], columns: int = 5, cell: int = 300
) -> list[Image.Image]:
    """Printable pages of `columns` x 6 frames, captioned with file name and capture settings."""
    pad, caption, rows = 18, 46, 6
    font, small = ImageFont.load_default(15), ImageFont.load_default(13)
    pages = []
    for start in range(0, len(photos), columns * rows):
        page = Image.new(
            "RGB", (pad + columns * (cell + pad), pad + rows * (cell * 2 // 3 + caption + pad)), (250, 249, 246)
        )
        draw = ImageDraw.Draw(page)
        for i, p in enumerate(photos[start : start + columns * rows]):
            x, y = pad + i % columns * (cell + pad), pad + i // columns * (cell * 2 // 3 + caption + pad)
            im = Image.fromarray(read(Path(p["path"])))
            im.thumbnail((cell, cell * 2 // 3))
            page.paste(im, (x + (cell - im.width) // 2, y + (cell * 2 // 3 - im.height) // 2))
            name = Path(p["path"]).name
            draw.text((x, y + cell * 2 // 3 + 6), name if len(name) < 38 else name[:35] + "...", (30, 30, 30), font)
            draw.text((x, y + cell * 2 // 3 + 26), settings(p), (110, 110, 110), small)
        pages.append(page)
    return pages


def settings(p: dict[str, Any]) -> str:
    s = p["shutter"]
    parts = [
        f"{p['focal']:g} mm" if p["focal"] else "",
        f"f/{p['aperture']:g}" if p["aperture"] else "",
        (f"{s:g} s" if s >= 0.5 else f"1/{round(1 / s)} s") if s else "",
        f"ISO {p['iso']:g}" if p["iso"] else "",
    ]
    return "   ".join(x for x in parts if x)
