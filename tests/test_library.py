from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from conftest import save, scene
from lightsift import library
from lightsift.library import Library, find_photos, split_shoots


def snapshot(d: Path) -> dict[str, tuple[str, int]]:
    return {
        str(p): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) for p in d.rglob("*") if p.is_file()
    }


def test_scan_never_changes_the_photo_folder(lib: Library, photos: Path):
    before = snapshot(photos)
    lib.scan(photos)
    assert snapshot(photos) == before


def test_scan_results(lib: Library, photos: Path):
    p = lib.scan(photos)
    assert (p.state, p.done, p.errors) == ("done", 5, 1)
    rows = {Path(r["path"]).name: r for r in lib.photos()}
    assert set(rows) == {"a.jpg", "a_small.jpg", "b.jpg", "c.png"}
    assert rows["a.jpg"]["camera"] == "Test Camera"
    assert rows["a.jpg"]["taken_at"] == "2026-03-01T10:00:00"
    assert rows["a.jpg"]["dup_group"] == rows["a_small.jpg"]["dup_group"] is not None
    assert rows["b.jpg"]["dup_group"] is None
    assert rows["a.jpg"]["shoot"] == rows["b.jpg"]["shoot"] != rows["c.png"]["shoot"]
    assert [e["path"] for e in lib.store.errors()] == [str(photos.resolve() / "broken.jpg")]


def test_one_suggestion_per_group(lib: Library, photos: Path):
    save(scene(1).resize((450, 300)), photos / "a_tiny.jpg")
    lib.scan(photos)
    tiny = next(r for r in lib.photos() if r["path"].endswith("a_tiny.jpg"))
    chosen = [r for r in lib.photos() if r["suggested"]]
    assert len(chosen) == 1 and chosen[0]["dup_group"] == tiny["dup_group"]
    assert chosen[0]["width"] == 900  # never the small copy


def test_gps_position_is_never_stored(lib: Library, photos: Path):
    lib.scan(photos)
    row = next(r for r in lib.photos() if r["path"].endswith("a.jpg"))
    assert row["has_gps"] == 1
    columns = {r["name"] for r in lib.store._all("PRAGMA table_info(photos)")}
    assert not {c for c in columns if "lat" in c or "lon" in c}


def test_second_scan_only_reads_changes(lib: Library, photos: Path):
    lib.scan(photos)
    save(scene(9), photos / "new.jpg")
    (photos / "b.jpg").unlink()
    p = lib.scan(photos)
    assert (p.done, p.skipped) == (2, 3)  # the new photo, and broken.jpg gets another try
    assert not any(r["path"].endswith("b.jpg") for r in lib.photos())


def test_scanning_one_folder_keeps_the_others(lib: Library, photos: Path, tmp_path: Path):
    lib.scan(photos)
    save(scene(5), tmp_path / "photos2" / "z.jpg")  # the name starts like the first folder on purpose
    lib.scan(tmp_path / "photos2")
    assert len(lib.photos()) == 5


def test_decisions_survive_a_moved_file(lib: Library, photos: Path):
    lib.scan(photos)
    photo_id = next(r["id"] for r in lib.photos() if r["path"].endswith("b.jpg"))
    lib.store.mark([photo_id], "pick")
    (photos / "b.jpg").rename(photos / "renamed.jpg")
    lib.scan(photos)
    assert next(r for r in lib.photos() if r["path"].endswith("renamed.jpg"))["mark"] == "pick"


def test_stopped_scan_keeps_its_work_and_continues(lib: Library, tmp_path: Path):
    for i in range(70):
        save(scene(i, (300, 200)), tmp_path / "many" / f"{i:02}.jpg")
    p = lib.scan(tmp_path / "many", lambda _: lib.stop())
    assert p.state == "stopped" and 0 < p.done < 70
    assert len(lib.photos()) == p.done
    lib.scan(tmp_path / "many")
    assert len(lib.photos()) == 70


def test_similar_search_finds_the_photo_itself_first(lib: Library, photos: Path):
    lib.scan(photos)
    a = next(r["id"] for r in lib.photos() if r["path"].endswith("a.jpg"))
    assert lib.similar(a)[0][0] == a
    assert lib.similar(12345) == []


def test_text_search_without_a_model_says_why(lib: Library):
    with pytest.raises(NotImplementedError, match="fetch-model"):
        lib.search("a dog")


def test_empty_folder(lib: Library, tmp_path: Path):
    (tmp_path / "empty").mkdir()
    assert lib.scan(tmp_path / "empty").state == "done"
    assert lib.photos() == []


def test_raw_next_to_jpeg_is_skipped(tmp_path: Path):
    for n in ("x.CR3", "x.JPG", "y.CR3", ".hidden.jpg", "z.txt"):
        (tmp_path / n).write_bytes(b"")
    assert [p.name for p in find_photos(tmp_path)] == ["x.JPG", "y.CR3"]


def test_split_shoots():
    t = ["2026-01-01T10:00:00", None, "2026-01-01T12:59:00", "2026-01-01T16:00:00"]
    assert split_shoots(t) == {0: 1, 2: 1, 3: 2}


def test_index_matches_database_order(lib: Library, photos: Path):
    lib.scan(photos)
    fresh = Library(lib.store, lib.embedder)
    a = lib.photos()[0]["id"]
    assert fresh.similar(a) == lib.similar(a)
    assert np.isclose(fresh.similar(a)[0][1], 1.0, atol=1e-3)


def test_unreadable_files_are_tried_again(lib: Library, photos: Path, monkeypatch):
    lib.scan(photos)
    assert [Path(e["path"]).name for e in lib.store.errors()] == ["broken.jpg"]
    real = library.load
    monkeypatch.setattr(library, "load", lambda p: real(photos / "b.jpg" if p.name == "broken.jpg" else p))
    p = lib.scan(photos)  # the file itself did not change: for example RAW support was installed since
    assert (p.total, p.errors, lib.store.errors()) == (1, 0, [])
