"""Speed, memory and duplicate detection of the real pipeline.

python benchmarks/pipeline.py <commons dir> --home <folder with models/> [--json out.json]
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil
from PIL import Image

from lightsift.embed import OnnxClip, load_embedder
from lightsift.library import Library
from lightsift.similarity import group, phash
from lightsift.store import Store


def peak_memory(stop: threading.Event, out: list[int]) -> None:
    me = psutil.Process()
    while not stop.wait(0.05):
        out[0] = max(out[0], me.memory_info().rss)


def scan_speed(folder: Path, embedder: OnnxClip) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "library.db")
        lib = Library(store, embedder)
        stop, peak = threading.Event(), [0]
        t = threading.Thread(target=peak_memory, args=(stop, peak))
        t.start()
        start = time.perf_counter()
        n = lib.scan(folder).done
        first = time.perf_counter() - start
        stop.set()
        t.join()
        start = time.perf_counter()
        lib.scan(folder)
        again = time.perf_counter() - start
        times = []
        for q in ["a boat at sunset", "snow on a mountain", "a red car", "people at a market"] * 5:
            s = time.perf_counter()
            lib.search(q)
            times.append(time.perf_counter() - s)
        store.close()
    return {
        "photos": n,
        "photos_per_s": round(n / first, 1),
        "rescan_s": round(again, 2),
        "peak_memory_mb": round(peak[0] / 1e6),
        "search_ms_median": round(float(np.median(times)) * 1000, 1),
    }


def index_speed(sizes: tuple[int, ...] = (10_000, 100_000)) -> list[dict]:
    """Ranking time on random vectors: simulated data, real arithmetic."""
    rng = np.random.default_rng(0)
    out = []
    for n in sizes:
        e = rng.normal(size=(n, 512)).astype(np.float32)
        times = []
        for _ in range(20):
            s = time.perf_counter()
            np.argsort(-(e @ e[0]))[:60]
            times.append(time.perf_counter() - s)
        out.append({"vectors": n, "ms_median": round(float(np.median(times)) * 1000, 1)})
    return out


def jpeg(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return Image.open(buf).convert("RGB")


VARIANTS = {
    "half size": lambda im: im.resize((im.width // 2, im.height // 2), Image.Resampling.LANCZOS),
    "JPEG quality 35": lambda im: jpeg(im, 35),
    "brighter x1.3": lambda im: im.point(lambda v: min(255, int(v * 1.3))),
    "crop 4% per side": lambda im: im.crop(
        (im.width // 25, im.height // 25, im.width - im.width // 25, im.height - im.height // 25)
    ),
    "black and white": lambda im: im.convert("L").convert("RGB"),
}


def duplicates(folder: Path, embedder: OnnxClip) -> dict:
    """Each photo plus five edited copies. A pair counts as right when both copies come from the same photo."""
    vectors, hashes, source, kinds = [], [], [], []
    for n, f in enumerate(sorted(folder.glob("*.jpg"))):
        with Image.open(f) as im:
            im = im.convert("RGB")
            im.thumbnail((1024, 1024))
        versions = [im] + [fn(im) for fn in VARIANTS.values()]
        arrays = [np.asarray(v) for v in versions]
        vectors.append(embedder.images(arrays))
        hashes += [phash(x) for x in arrays]
        source += [n] * len(versions)
        kinds += ["original", *VARIANTS]
    label = np.full(len(source), -1)
    for g, members in enumerate(group(np.concatenate(vectors), hashes, [None] * len(source))):
        label[members] = g
    src = np.array(source)
    i, j = np.triu_indices(len(src), 1)
    said, true = (label[i] == label[j]) & (label[i] >= 0), src[i] == src[j]
    step = len(VARIANTS) + 1
    found = {
        k: round(float(np.mean([label[o] >= 0 and label[o] == label[o + v] for o in range(0, len(src), step)])), 3)
        for v, k in enumerate(VARIANTS, 1)
    }
    return {
        "photos": len(src) // step,
        "pair_precision": round(float((said & true).sum() / max(1, said.sum())), 4),
        "pair_recall": round(float((said & true).sum() / true.sum()), 4),
        "found_by_kind": found,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--home", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    embedder = load_embedder(a.home, cpu_only=True)
    if not isinstance(embedder, OnnxClip):
        raise SystemExit("the CLIP weights are missing in " + str(a.home))
    report = {
        "machine": f"{platform.processor()}, {psutil.cpu_count(False)} cores, {platform.system()}",
        "scan": scan_speed(a.data / "img", embedder),
        "index_simulated": index_speed(),
        "duplicates": duplicates(a.data / "img", embedder),
    }
    print(json.dumps(report, indent=1))
    if a.json:
        a.json.write_text(json.dumps(report, indent=1), "utf-8")


if __name__ == "__main__":
    main()
