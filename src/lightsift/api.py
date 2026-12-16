"""Local HTTP API for the web interface.

It is meant for one person on one computer. The server listens on 127.0.0.1, checks the Host header (a web page
elsewhere could otherwise reach it through DNS rebinding) and refuses cross-site requests. Images are addressed by
id, never by path, so a request cannot name a file that was not scanned.
"""

from __future__ import annotations

import io
import threading
from collections import OrderedDict
from dataclasses import asdict
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from . import __version__, export, quality
from .imaging import UnreadableImage, load
from .library import Library

WEB = Path(__file__).parent / "web"


class PreviewSize(IntEnum):
    """Fixed sizes keep the cache small. (A Literal[480, 1600] would reject the query text "480".)"""

    grid = 480
    loupe = 1600


class ScanBody(BaseModel):
    folder: str = Field(min_length=1, max_length=1000)


class MarkBody(BaseModel):
    ids: list[int] = Field(min_length=1, max_length=10_000)
    mark: Literal["pick", "reject"] | None


class ExportBody(BaseModel):
    ids: list[int] = Field(min_length=1, max_length=100_000)
    format: Literal["csv", "json", "sheet"]


class Previews:
    """Small in-memory cache of encoded previews, oldest dropped first."""

    def __init__(self, limit: int = 600):
        self._items: OrderedDict[tuple[int, int, str], bytes] = OrderedDict()
        self._limit, self._lock = limit, threading.Lock()

    def get(self, photo_id: int, size: int, path: Path) -> bytes:
        key = (photo_id, size, str(path.stat().st_mtime_ns))
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        buf = io.BytesIO()
        Image.fromarray(load(path, size).rgb).save(buf, "JPEG", quality=84)
        with self._lock:
            self._items[key] = buf.getvalue()
            while len(self._items) > self._limit:
                self._items.popitem(last=False)
        return buf.getvalue()


def create_app(lib: Library, allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost")) -> FastAPI:
    app = FastAPI(
        title="LightSift", version=__version__, docs_url=None, redoc_url=None, openapi_url="/api/openapi.json"
    )
    previews = Previews()

    @app.middleware("http")
    async def same_site_only(request: Request, call_next: Any) -> Response:
        if request.headers.get("sec-fetch-site", "none") not in ("none", "same-origin"):
            return JSONResponse({"detail": "cross-site requests are not allowed"}, 403)
        response: Response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        return {
            "version": __version__,
            "model": lib.embedder.name,
            "provider": getattr(lib.embedder, "provider", None),
            "text_search": lib.embedder.name != "colour-layout",
            "progress": asdict(lib.progress),
        }

    @app.post("/api/scan", status_code=202)
    def scan(body: ScanBody) -> dict[str, str]:
        folder = Path(body.folder.strip().strip('"')).expanduser()
        if not folder.is_absolute() or not folder.is_dir():
            raise HTTPException(422, "That folder does not exist. Give the full path of a folder on this computer.")
        if lib.progress.state in ("scanning", "grouping"):
            raise HTTPException(409, "A scan is already running.")
        lib.progress.state = "scanning"
        threading.Thread(target=_scan_quietly, args=(lib, folder), daemon=True).start()
        return {"folder": str(folder)}

    @app.post("/api/scan/stop")
    def stop() -> dict[str, bool]:
        lib.stop()
        return {"ok": True}

    @app.get("/api/photos")
    def photos() -> list[dict[str, Any]]:
        return [_public(p) for p in lib.photos()]

    @app.get("/api/errors")
    def errors() -> list[dict[str, Any]]:
        return lib.store.errors()

    @app.get("/api/search")
    def search(q: str, limit: int = 60) -> list[tuple[int, float]]:
        if not q.strip():
            raise HTTPException(422, "Type what the photo shows.")
        try:
            return lib.search(q.strip()[:300], max(1, min(limit, 500)))
        except NotImplementedError as e:
            raise HTTPException(409, str(e)) from e

    @app.get("/api/photos/{photo_id}/similar")
    def similar(photo_id: int, limit: int = 60) -> list[tuple[int, float]]:
        return lib.similar(photo_id, max(1, min(limit, 500)))

    @app.get("/api/photos/{photo_id}/image")
    def image(photo_id: int, size: PreviewSize = PreviewSize.grid) -> Response:
        path = lib.store.photo_path(photo_id)
        if path is None:
            raise HTTPException(404, "Unknown photo.")
        try:
            data = previews.get(photo_id, size, path)
        except (OSError, UnreadableImage) as e:
            raise HTTPException(410, "The file was moved or can no longer be read.") from e
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.post("/api/mark")
    def mark(body: MarkBody) -> dict[str, bool]:
        lib.store.mark(body.ids, body.mark)
        return {"ok": True}

    @app.post("/api/export")
    def export_(body: ExportBody) -> Response:
        wanted = set(body.ids)
        chosen = [p for p in lib.photos() if p["id"] in wanted]
        if not chosen:
            raise HTTPException(404, "None of these photos are in the library.")
        if body.format == "sheet":
            if len(chosen) > 600:
                raise HTTPException(422, "A contact sheet can hold up to 600 photos. Select fewer.")
            pages = export.contact_sheet(chosen, lambda p: load(p, 480).rgb)
            buf = io.BytesIO()
            pages[0].save(buf, "PDF", save_all=True, append_images=pages[1:], resolution=150)
            return _download(buf.getvalue(), "application/pdf", "contact-sheet.pdf")
        if body.format == "csv":
            return _download(export.to_csv(chosen).encode("utf-8-sig"), "text/csv; charset=utf-8", "lightsift.csv")
        return _download(export.to_json(chosen).encode(), "application/json", "lightsift.json")

    if (WEB / "index.html").exists():
        app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


def _scan_quietly(lib: Library, folder: Path) -> None:
    try:
        lib.scan(folder)
    except Exception as e:  # the interface shows progress.message; the thread must not die silently
        lib.progress.state, lib.progress.message = "failed", str(e)


_LIMITS = {
    "focus": quality.Thresholds.soft,
    "value_p75": quality.Thresholds.dark,
    "clip_high": quality.Thresholds.bright,
}


def _public(p: dict[str, Any]) -> dict[str, Any]:
    path = Path(p["path"])
    return {k: v for k, v in p.items() if k != "sha256"} | {
        "name": path.name,
        "folder": path.parent.name,
        "limits": _LIMITS,
    }


def _download(data: bytes, kind: str, name: str) -> Response:
    return Response(data, media_type=kind, headers={"Content-Disposition": f'attachment; filename="{name}"'})
