"""Measure the focus, exposure and duplicate detectors on labelled data.

    python benchmarks/detectors.py <commons dir> [--json out.json]

Labels are made, not guessed: CC0 photographs that Commons reviewers marked as quality images are the clean class,
and controlled damage is added to them. Photos are split in two by file name hash: the tuning half chooses
thresholds, the test half is what gets reported. Synthetic blur is easier than real missed focus, so read these
numbers as "the detector works as designed", not as accuracy on your own library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from lightsift import quality
from lightsift.imaging import ANALYSIS_SIZE

Array = np.ndarray


def to_linear(x: Array) -> Array:
    x = x.astype(np.float32) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(x: Array) -> Array:
    x = np.clip(x, 0, 1)
    return (np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055) * 255 + 0.5).astype(np.uint8)


def ev(x: Array, stops: float) -> Array:
    return to_srgb(to_linear(x) * 2.0**stops)


def defocus(x: Array, radius: int) -> Array:
    """Disc kernel: the shape a lens gives an out-of-focus point."""
    y, z = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    k = (y * y + z * z <= radius * radius).astype(np.float32)
    return to_srgb(cv2.filter2D(to_linear(x), -1, k / k.sum()))


def shake(x: Array, length: int, angle: float) -> Array:
    k = np.zeros((length, length), np.float32)
    k[length // 2] = 1
    m = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1)
    k = cv2.warpAffine(k, m, (length, length))
    return to_srgb(cv2.filter2D(to_linear(x), -1, k / k.sum()))


def shallow_focus(x: Array) -> Array:
    """A sharp subject on a strongly blurred background. This must NOT be flagged as soft."""
    h, w = x.shape[:2]
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, (w // 2, h // 2), (w // 5, h // 4), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 12)[..., None]
    return (x * mask + defocus(x, 14) * (1 - mask)).astype(np.uint8)


DAMAGE: dict[str, tuple[str, Callable[[Array], Array]]] = {
    "original": ("clean", lambda x: x),
    "shallow focus": ("clean", shallow_focus),
    "defocus 3 px": ("soft", lambda x: defocus(x, 3)),
    "defocus 5 px": ("soft", lambda x: defocus(x, 5)),
    "defocus 9 px": ("soft", lambda x: defocus(x, 9)),
    "shake 13 px": ("soft", lambda x: shake(x, 13, 30)),
    "shake 25 px": ("soft", lambda x: shake(x, 25, 70)),
    "-3 EV": ("dark", lambda x: ev(x, -3)),
    "-4 EV": ("dark", lambda x: ev(x, -4)),
    "+2 EV": ("bright", lambda x: ev(x, 2)),
    "+3 EV": ("bright", lambda x: ev(x, 3)),
}


def is_test(path: Path) -> bool:
    return hashlib.sha256(path.name.encode()).digest()[0] % 2 == 1


def fit(x: Array) -> Array:
    im = Image.fromarray(x)
    im.thumbnail((ANALYSIS_SIZE, ANALYSIS_SIZE), Image.Resampling.LANCZOS)
    return np.asarray(im)


def baselines(x: Array) -> dict[str, float]:
    """Common focus measures, for comparison."""
    g = cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 0.6)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    tiles = np.sort([t.var() for row in np.array_split(lap, 10) for t in np.array_split(row, 10, axis=1)])
    return {"laplacian_variance": float(lap.var()), "laplacian_best_tiles": float(tiles[-3:].mean())}


def measure_all(path: Path) -> list[dict]:
    full = np.asarray(Image.open(path).convert("RGB"))  # damage is applied at full size, then analysed as usual
    rows = []
    for name, (label, fn) in DAMAGE.items():
        x = fit(fn(full))
        rows.append(
            dict(file=path.name, test=is_test(path), damage=name, label=label, **quality.measure(x), **baselines(x))
        )
    return rows


def auc(pos: Array, neg: Array) -> float:
    """Probability that a random positive scores higher than a random negative."""
    order = np.concatenate([pos, neg])
    ranks = np.empty(len(order))
    for v in np.unique(order):
        where = order == v
        ranks[where] = (order < v).sum() + (where.sum() + 1) / 2
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def best_threshold(pos: Array, neg: Array) -> float:
    """Highest F1 on the tuning half, for a rule 'flag when score > threshold'."""
    cuts = np.unique(np.concatenate([pos, neg]))
    cuts = (cuts[1:] + cuts[:-1]) / 2
    f1 = [2 * (pos > c).sum() / (len(pos) + (pos > c).sum() + (neg > c).sum()) for c in cuts]
    return float(cuts[int(np.argmax(f1))])


RULES = {  # detector -> {metric: sign}; sign -1 means "low value is bad"
    "soft": {"laplacian_variance": -1, "laplacian_best_tiles": -1, "focus": -1},
    "dark": {"value_p50": -1, "value_p75": -1},
    "bright": {"clip_high": 1, "value_p25": 1},
}


def report_detectors(rows: list[dict]) -> dict:
    out: dict = {}
    for label, metrics in RULES.items():
        # exposure detectors are judged against everything that is not exposure-damaged, and the reverse
        negatives = {"soft": ("clean", "dark", "bright"), "dark": ("clean", "soft"), "bright": ("clean", "soft")}[label]
        out[label] = {}
        for metric, sign in metrics.items():

            def pick(test: bool, labels: tuple[str, ...], m: str = metric, s: int = sign) -> Array:
                return np.array([s * r[m] for r in rows if r["test"] is test and r["label"] in labels])

            cut = best_threshold(pick(False, (label,)), pick(False, negatives))
            pos, neg = pick(True, (label,)), pick(True, negatives)
            tp, fp = int((pos > cut).sum()), int((neg > cut).sum())
            out[label][metric] = {
                "auc": round(auc(pos, neg), 4),
                "threshold": round(sign * cut, 4),
                "precision": round(tp / max(1, tp + fp), 4),
                "recall": round(tp / len(pos), 4),
                "flagged_by_kind": {
                    d: round(
                        float(np.mean([sign * r[metric] > cut for r in rows if r["test"] and r["damage"] == d])), 3
                    )
                    for d in DAMAGE
                },
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    files = sorted((a.data / "img").glob("*.jpg"))
    with ThreadPoolExecutor(6) as ex:
        rows = [r for rs in ex.map(measure_all, files) for r in rs]
    n_test = sum(is_test(f) for f in files)
    result = {"photos": len(files), "tuning": len(files) - n_test, "test": n_test, "detectors": report_detectors(rows)}
    print(json.dumps(result, indent=1))
    if a.json:
        a.json.write_text(json.dumps(result, indent=1), "utf-8")


if __name__ == "__main__":
    main()
