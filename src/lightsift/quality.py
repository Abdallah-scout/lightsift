"""Measured quality signals: focus, camera shake and exposure.

These are measurements, not opinions about a photo. Thresholds live in `Thresholds` and were chosen on the
tuning half of the benchmark data only; benchmarks/detectors.py reports the result on the other half.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

GRID = 12
DIRECTIONS = np.radians(np.arange(0, 180, 22.5))


@dataclass(frozen=True)
class Thresholds:
    soft: float = 0.503  # focus below this: nothing in the frame is in focus
    dark: float = 84.0  # 75th percentile of the brightest channel
    bright: float = 0.02  # share of the frame with no detail left in any channel


def _tiles(a: np.ndarray) -> np.ndarray:
    """Mean of `a` over a GRID x GRID partition, flattened."""
    h, w = a.shape
    a = a[: h - h % GRID, : w - w % GRID]
    return a.reshape(GRID, a.shape[0] // GRID, GRID, a.shape[1] // GRID).mean(axis=(1, 3)).ravel()


def focus(gray: np.ndarray) -> float:
    """How sharp the sharpest part of the frame is, 0 to 1. `gray` is float32 at the analysis scale.

    Blur the image again and see how much gradient energy disappears: a sharp edge loses a lot, an edge that is
    already soft loses little (the idea of Crete et al., 2007). Three choices make it useful for photographs:

    * It is a ratio, so it does not depend on contrast or brightness, unlike the variance of the Laplacian.
    * Only the best few tiles count, so a blurred background behind a sharp subject is fine.
    * It is measured in eight directions and the worst one counts. Camera shake destroys detail along the movement
      and keeps it across, so a measure that mixes directions misses it.
    """
    g = cv2.GaussianBlur(gray, (0, 0), 0.6)  # keeps sensor noise from looking like detail
    again = cv2.GaussianBlur(g, (0, 0), 1.0)

    def structure(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gx, gy = cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)
        return _tiles(gx * gx), _tiles(gy * gy), _tiles(gx * gy)

    def energy(t: tuple[np.ndarray, np.ndarray, np.ndarray], angle: float) -> np.ndarray:
        """Mean squared derivative along `angle`, from the structure tensor."""
        c, s = np.cos(angle), np.sin(angle)
        return c * c * t[0] + s * s * t[1] + 2 * c * s * t[2] + 0.05

    before, after = structure(g), structure(again)
    detailed = np.argsort(before[0] + before[1])[-GRID * GRID // 4 :]  # flat sky has no focus to measure
    loss = np.stack([1 - energy(after, a) / energy(before, a) for a in DIRECTIONS])[:, detailed]
    # Best tiles first, worst direction second. The other order fails on a tile that holds one straight edge: it has
    # no detail along that edge, which looks like shake. Shake is the same in the whole frame, such an edge is not.
    best = np.sort(loss, axis=1)[:, -3:].mean(axis=1)
    return float(best.min())


def exposure(rgb: np.ndarray) -> dict[str, float]:
    """Judged on the brightest channel: luma under-reads saturated light (pure red at full power is luma 76)."""
    value = rgb.max(axis=2)
    p25, p50, p75 = np.percentile(value, (25, 50, 75))
    return {
        "value_p25": float(p25),
        "value_p50": float(p50),
        "value_p75": float(p75),
        "clip_high": float((rgb.min(axis=2) >= 250).mean()),  # all channels gone: no detail to recover
        "clip_low": float((value <= 4).mean()),
    }


def measure(rgb: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return {k: round(v, 4) for k, v in ({"focus": focus(gray)} | exposure(rgb)).items()}


def flags(m: dict[str, float], t: Thresholds | None = None) -> list[str]:
    """Warnings for a person to check. Nothing is ever rejected or deleted because of a flag."""
    t = t or Thresholds()
    out = []
    if m["focus"] < t.soft:
        out.append("soft")
    if m["value_p75"] < t.dark:
        out.append("dark")
    if m["clip_high"] > t.bright:
        out.append("bright")
    return out
