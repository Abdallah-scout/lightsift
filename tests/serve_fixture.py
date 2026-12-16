"""Server for the browser tests: an empty library and a folder of made-up pictures. Not a unit test."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import uvicorn
from PIL import ImageFilter

from conftest import save, scene
from lightsift.api import create_app
from lightsift.embed import ColorEmbedder
from lightsift.library import Library
from lightsift.store import Store

if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        photos = Path(tmp) / "photos"
        # Flat shapes sit close to the soft threshold (test_measures documents it), so give them photo-like texture.
        for i in range(40):
            size = (900, 600) if i % 3 else (600, 900)
            save(scene(i, size, 24), photos / f"{i:02}.jpg", f"2026:03:{1 + i // 20:02} 10:{i:02}:00")
        soft = scene(0, (600, 900), 24).filter(ImageFilter.GaussianBlur(4))
        save(soft, photos / "00_soft.jpg", "2026:03:01 10:00:05")
        app = create_app(Library(Store(Path(tmp) / "library.db"), ColorEmbedder()))
        app.add_api_route("/test/folder", lambda: str(photos))
        app.router.routes.insert(0, app.router.routes.pop())  # before the catch-all static files
        uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
