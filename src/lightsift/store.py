"""SQLite storage. One row per file; a person's decisions are kept by content hash, so they survive moved files."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos(
  id INTEGER PRIMARY KEY,
  path TEXT UNIQUE NOT NULL,
  size INTEGER NOT NULL, mtime REAL NOT NULL,
  error TEXT,
  sha256 TEXT, width INTEGER, height INTEGER,
  camera TEXT, lens TEXT, taken_at TEXT, iso REAL, shutter REAL, aperture REAL, focal REAL, has_gps INTEGER,
  measures TEXT, phash TEXT, embedding BLOB, model TEXT,
  shoot INTEGER, dup_group INTEGER, category TEXT
);
CREATE INDEX IF NOT EXISTS photos_sha ON photos(sha256);
CREATE TABLE IF NOT EXISTS decisions(
  sha256 TEXT PRIMARY KEY,
  mark TEXT NOT NULL CHECK (mark IN ('pick', 'reject'))
);
"""
META = ("camera", "lens", "taken_at", "iso", "shutter", "aperture", "focal", "has_gps")
_COLUMNS = (
    "p.id, p.path, p.size, p.width, p.height, p.sha256, p.camera, p.lens, p.taken_at, p.iso, p.shutter, p.aperture, "
    "p.focal, p.has_gps, p.measures, p.shoot, p.dup_group, p.category, d.mark"
)


class Store:
    """One connection guarded by a lock: simple, and fast enough because every write is batched."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _all(self, sql: str, args: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, tuple(args)).fetchall()

    def known(self) -> dict[str, tuple[int, float, str | None]]:
        """path -> (size, mtime, model), used to skip files that did not change."""
        return {r["path"]: (r["size"], r["mtime"], r["model"]) for r in self._all("SELECT * FROM photos")}

    def save(self, rows: list[dict[str, Any]]) -> None:
        cols = ("path", "size", "mtime", "error", "sha256", "width", "height", *META, "measures", "phash", "embedding",
                "model")  # fmt: skip
        sets = ", ".join(f"{c}=excluded.{c}" for c in cols[1:])
        sql = (
            f"INSERT INTO photos({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
            f"ON CONFLICT(path) DO UPDATE SET {sets}"
        )
        with self._tx() as db:
            db.executemany(sql, [tuple(r.get(c) for c in cols) for r in rows])

    def forget(self, paths: list[str]) -> None:
        """Remove rows of files that no longer exist. Never touches the files."""
        with self._tx() as db:
            db.executemany("DELETE FROM photos WHERE path=?", [(p,) for p in paths])

    def features(self, model: str) -> list[sqlite3.Row]:
        return self._all(
            "SELECT id, embedding, phash, taken_at FROM photos WHERE error IS NULL AND model=? ORDER BY id", (model,)
        )

    def set_groups(self, shoots: dict[int, int], dups: dict[int, int], categories: dict[int, str]) -> None:
        with self._tx() as db:
            db.execute("UPDATE photos SET shoot=NULL, dup_group=NULL, category=NULL")
            db.executemany("UPDATE photos SET shoot=? WHERE id=?", [(v, k) for k, v in shoots.items()])
            db.executemany("UPDATE photos SET dup_group=? WHERE id=?", [(v, k) for k, v in dups.items()])
            db.executemany("UPDATE photos SET category=? WHERE id=?", [(v, k) for k, v in categories.items()])

    def photos(self) -> list[dict[str, Any]]:
        sql = f"SELECT {_COLUMNS} FROM photos p LEFT JOIN decisions d USING (sha256) WHERE p.error IS NULL"
        rows = [dict(r) for r in self._all(sql + " ORDER BY p.taken_at IS NULL, p.taken_at, p.path")]
        for r in rows:
            r["measures"] = json.loads(r["measures"])
        return rows

    def photo_path(self, photo_id: int) -> Path | None:
        rows = self._all("SELECT path FROM photos WHERE id=? AND error IS NULL", (photo_id,))
        return Path(rows[0]["path"]) if rows else None

    def errors(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._all("SELECT path, error FROM photos WHERE error IS NOT NULL ORDER BY path")]

    def mark(self, photo_ids: list[int], mark: str | None) -> None:
        with self._tx() as db:
            for i in photo_ids:
                if mark is None:
                    db.execute("DELETE FROM decisions WHERE sha256=(SELECT sha256 FROM photos WHERE id=?)", (i,))
                else:
                    db.execute(
                        "INSERT INTO decisions(sha256, mark) SELECT sha256, ? FROM photos "
                        "WHERE id=? AND sha256 NOTNULL ON CONFLICT(sha256) DO UPDATE SET mark=excluded.mark",
                        (mark, i),
                    )


def unpack(rows: list[sqlite3.Row], dim: int) -> np.ndarray:
    if not rows:
        return np.zeros((0, dim), np.float32)
    return np.frombuffer(b"".join(r["embedding"] for r in rows), np.float32).reshape(len(rows), dim)
