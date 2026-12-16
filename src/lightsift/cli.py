"""Command line: lightsift scan | search | serve | export | fetch-model."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__, export
from .embed import ColorEmbedder, data_dir, fetch_model, load_embedder
from .imaging import load
from .library import Library, Progress
from .store import Store


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="lightsift", description="Local photo culling and search. Originals are read-only."
    )
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--home", type=Path, default=data_dir(), help="where the index and the model are kept")
    ap.add_argument("--cpu", action="store_true", help="do not use a GPU even if one is available")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("scan", help="analyse a folder")
    p.add_argument("folder", type=Path)
    p = sub.add_parser("search", help="find photos by description")
    p.add_argument("text")
    p.add_argument("-n", type=int, default=10)
    p = sub.add_parser("serve", help="open the web interface")
    p.add_argument("--port", type=int, default=8420)
    p = sub.add_parser("export", help="write results to a new file: .csv, .json or .pdf (contact sheet)")
    p.add_argument("file", type=Path)
    p.add_argument("--picks", action="store_true", help="only photos marked as pick")
    sub.add_parser("fetch-model", help="download the CLIP weights (167 MB)")
    return ap


def _show(p: Progress) -> None:
    print(f"\r{p.done}/{p.total} analysed, {p.skipped} unchanged, {p.errors} unreadable", end="", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    if a.command == "fetch-model":
        for path in fetch_model(
            a.home, lambda n, done: print(f"\r{n}: {done >> 20} MB", end="", file=sys.stderr)
        ).values():
            print(f"\n{path}")
        return 0
    if a.command == "export" and a.file.exists():
        print(f"{a.file} already exists; choose a new name.", file=sys.stderr)
        return 2
    store = Store(a.home / "library.db")
    try:
        lib = Library(store, load_embedder(a.home, a.cpu))
        if isinstance(lib.embedder, ColorEmbedder):
            print("CLIP weights not found: text search is off. Run `lightsift fetch-model`.", file=sys.stderr)
        return _run(a, lib)
    except (NotImplementedError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        store.close()


def _run(a: argparse.Namespace, lib: Library) -> int:
    if a.command == "scan":
        lib.scan(a.folder, _show)
        rows = lib.photos()
        warned = sum(bool(r["flags"]) for r in rows)
        groups = len({r["dup_group"] for r in rows} - {None})
        print(f"\n{len(rows)} photos, {warned} with warnings, {groups} groups of similar shots")
    elif a.command == "search":
        paths = {r["id"]: r["path"] for r in lib.photos()}
        for photo_id, score in lib.search(a.text, a.n):
            print(f"{score:.3f}  {paths[photo_id]}")
    elif a.command == "export":
        rows = [r for r in lib.photos() if not a.picks or r["mark"] == "pick"]
        if not rows:
            raise ValueError("nothing to export")
        kind = a.file.suffix.lower()
        if kind == ".pdf":
            pages = export.contact_sheet(rows, lambda p: load(p, 480).rgb)
            pages[0].save(a.file, save_all=True, append_images=pages[1:], resolution=150)
        elif kind == ".csv":
            a.file.write_text(export.to_csv(rows), "utf-8-sig", newline="")
        elif kind == ".json":
            a.file.write_text(export.to_json(rows), "utf-8")
        else:
            raise ValueError("the file name must end in .csv, .json or .pdf")
        print(f"{len(rows)} photos written to {a.file}")
    else:
        import uvicorn

        from .api import create_app

        print(f"LightSift runs at http://127.0.0.1:{a.port}  (Ctrl+C to stop)")
        uvicorn.run(create_app(lib), host="127.0.0.1", port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
