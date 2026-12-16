"""Scanning, grouping and searching. This is the part to read first."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np

from . import quality, similarity
from .embed import Embedder
from .imaging import IMAGE_EXTENSIONS, RAW_EXTENSIONS, UnreadableImage, load
from .store import Store, unpack

BATCH = 16
SHOOT_GAP_HOURS = 3.0
CATEGORIES = {
    "Landscape": ["a landscape photo of mountains or hills", "a photo of the sea and the coast"],
    "Architecture": ["a photo of a building", "a photo of the interior of a building"],
    "Street": ["a street photo of people in a city", "a photo of a busy market"],
    "Portrait": ["a portrait photo of a person", "a close-up photo of a face"],
    "Event": ["a photo of a crowd at an event", "a photo of a concert or a ceremony"],
    "Food": ["a photo of food on a plate", "a photo of a drink on a table"],
    "Animal": ["a photo of an animal", "a photo of a bird"],
    "Plant": ["a close-up photo of a flower", "a photo of plants and leaves"],
    "Vehicle": ["a photo of a car", "a photo of a train", "a photo of a boat"],
    "Night": ["a photo of a city at night", "a photo taken at night with lights"],
}


@dataclass
class Progress:
    state: str = "idle"  # idle | scanning | grouping | done | stopped | failed
    total: int = 0
    done: int = 0
    skipped: int = 0
    errors: int = 0
    message: str = ""


@dataclass
class Library:
    store: Store
    embedder: Embedder
    workers: int = max(1, (os.cpu_count() or 2) // 2)
    progress: Progress = field(default_factory=Progress)

    def __post_init__(self) -> None:
        self._stop = threading.Event()
        self._busy = threading.Lock()
        self._index: tuple[np.ndarray, np.ndarray] | None = None  # (ids, embeddings)

    # ---- scanning ----------------------------------------------------------------------------------------------

    def stop(self) -> None:
        self._stop.set()

    def scan(self, folder: Path, on_progress: Callable[[Progress], None] | None = None) -> Progress:
        """Analyse new and changed photos below `folder`, then regroup. Safe to stop and to run again."""
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("a scan is already running")
        try:
            self._stop.clear()
            self.progress = p = Progress(state="scanning")
            folder = folder.resolve(strict=True)
            found = {str(f): f.stat() for f in find_photos(folder)}
            known = self.store.known()
            gone = [k for k in known if Path(k).is_relative_to(folder) and k not in found]
            self.store.forget(gone)
            todo = [
                (path, st.st_size, st.st_mtime)
                for path, st in found.items()
                if known.get(path) != (st.st_size, st.st_mtime, self.embedder.name)
            ]
            p.total, p.skipped = len(todo), len(found) - len(todo)
            for batch in self._analysed(todo):
                self._embed(batch)
                self.store.save(batch)  # a batch is the unit of work: a stop or a crash loses at most one
                p.done += len(batch)
                p.errors += sum(r["error"] is not None for r in batch)
                if on_progress:
                    on_progress(p)
            p.state = "grouping"
            self.regroup()
            p.state = "stopped" if self._stop.is_set() else "done"
        except BaseException as e:
            self.progress.state, self.progress.message = "failed", str(e)
            raise
        finally:
            self._busy.release()
        return p

    def _analysed(self, todo: list[tuple[str, int, float]]) -> Iterator[list[dict[str, Any]]]:
        """Decode and measure in threads (OpenCV and Pillow release the GIL). The queue is bounded, so memory does
        not grow with the size of the library."""
        jobs = iter(todo)
        with ThreadPoolExecutor(self.workers) as pool:
            queue: list[Future[dict[str, Any]]] = [pool.submit(analyse, *j) for j in islice(jobs, BATCH * 2)]
            while queue:
                batch = [f.result() for f in queue[:BATCH]]
                queue = queue[BATCH:]
                if not self._stop.is_set():
                    queue += [pool.submit(analyse, *j) for j in islice(jobs, BATCH)]
                yield batch

    def _embed(self, batch: list[dict[str, Any]]) -> None:
        good = [r for r in batch if r["error"] is None]
        if good:
            for r, e in zip(good, self.embedder.images([r.pop("rgb") for r in good]), strict=True):
                r["embedding"] = e.tobytes()
        for r in good:  # a file that failed stays without a model, so the next scan tries it again
            r["model"] = self.embedder.name

    # ---- grouping ----------------------------------------------------------------------------------------------

    def regroup(self) -> None:
        rows = self.store.features(self.embedder.name)
        ids = np.array([r["id"] for r in rows], np.int64)
        emb = unpack(rows, self.embedder.dim)
        taken = [r["taken_at"] for r in rows]
        dups = similarity.group(emb, [int(r["phash"], 16) for r in rows], taken)
        self.store.set_groups(
            {int(ids[i]): s for i, s in split_shoots(taken).items()},
            {int(ids[i]): n for n, g in enumerate(dups, 1) for i in g},
            {int(ids[i]): c for i, c in enumerate(self._categories(emb))},
        )
        self._index = (ids, emb)

    def _categories(self, emb: np.ndarray) -> list[str]:
        try:
            prompts = [self.embedder.texts(p).mean(axis=0) for p in CATEGORIES.values()]
        except NotImplementedError:
            return []
        table = np.stack([p / np.linalg.norm(p) for p in prompts])
        names = list(CATEGORIES)
        return [names[i] for i in (emb @ table.T).argmax(axis=1)] if len(emb) else []

    # ---- search ------------------------------------------------------------------------------------------------

    def _ranked(self, query: np.ndarray, limit: int) -> list[tuple[int, float]]:
        if self._index is None:
            rows = self.store.features(self.embedder.name)
            self._index = (np.array([r["id"] for r in rows], np.int64), unpack(rows, self.embedder.dim))
        ids, emb = self._index
        scores = emb @ query
        return [(int(ids[i]), round(float(scores[i]), 4)) for i in np.argsort(-scores)[:limit]]

    def search(self, text: str, limit: int = 60) -> list[tuple[int, float]]:
        """Photos closest to a description, best first. Exact search: no approximate index is needed at this size."""
        return self._ranked(self.embedder.texts([text])[0], limit)

    def similar(self, photo_id: int, limit: int = 60) -> list[tuple[int, float]]:
        self._ranked(np.zeros(self.embedder.dim, np.float32), 0)  # makes sure the index is loaded
        assert self._index is not None
        ids, emb = self._index
        at = np.nonzero(ids == photo_id)[0]
        return self._ranked(emb[at[0]], limit) if len(at) else []

    def photos(self) -> list[dict[str, Any]]:
        rows = self.store.photos()
        for r in rows:
            r["flags"] = quality.flags(r["measures"])
        best: dict[int, dict[str, Any]] = {}
        for r in rows:  # suggestion inside a group: see _keep_order
            g = r["dup_group"]
            if g is not None and (g not in best or _keep_order(r) > _keep_order(best[g])):
                best[g] = r
        for r in rows:
            r["suggested"] = r["dup_group"] is not None and best[r["dup_group"]] is r
        return rows


def _keep_order(r: dict[str, Any]) -> tuple[int, int, float]:
    """No warnings first, then resolution, then focus. Versions without a "soft" warning differ in focus by less than
    the measure can tell apart, so a small crop must not beat the full-size original on that."""
    return -len(r["flags"]), r["width"] * r["height"], r["measures"]["focus"]


def find_photos(folder: Path) -> Iterator[Path]:
    """Photos below `folder`. Links are not followed. A RAW file next to its JPEG is skipped: same picture."""
    for root, dirs, names in os.walk(folder, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith((".", "$")))
        stems = {Path(n).stem.lower() for n in names if Path(n).suffix.lower() in IMAGE_EXTENSIONS}
        for n in sorted(names):
            path = Path(root, n)
            ext = path.suffix.lower()
            if n.startswith(".") or path.is_symlink():
                continue
            if ext in IMAGE_EXTENSIONS or (ext in RAW_EXTENSIONS and path.stem.lower() not in stems):
                yield path


def analyse(path: str, size: int, mtime: float) -> dict[str, Any]:
    row: dict[str, Any] = {"path": path, "size": size, "mtime": mtime, "error": None}
    try:
        photo = load(Path(path))
    except (UnreadableImage, OSError) as e:
        row["error"] = str(e)[:300] or type(e).__name__
        return row
    row |= photo.meta
    row |= {
        "sha256": photo.sha256,
        "width": photo.width,
        "height": photo.height,
        "measures": json.dumps(quality.measure(photo.rgb)),
        "phash": f"{similarity.phash(photo.rgb):016x}",
        "rgb": photo.rgb,
    }
    return row


def split_shoots(taken: list[str | None], gap_hours: float = SHOOT_GAP_HOURS) -> dict[int, int]:
    """Index -> shoot number. A new shoot starts after `gap_hours` without a photo; undated photos get none."""
    dated = sorted((datetime.fromisoformat(t), i) for i, t in enumerate(taken) if t)
    out: dict[int, int] = {}
    shoot, last = 0, None
    for when, i in dated:
        if last is None or (when - last).total_seconds() > gap_hours * 3600:
            shoot += 1
        out[i], last = shoot, when
    return out
