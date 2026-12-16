"""Near-duplicate grouping from embeddings, perceptual hashes and capture time."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime

import cv2
import numpy as np


@dataclass(frozen=True)
class Rules:
    same_cosine: float = 0.85  # same frame, re-saved: needs both signals
    same_bits: int = 10
    burst_cosine: float = 0.90  # different frames of one moment
    burst_seconds: float = 15.0


def phash(rgb: np.ndarray) -> int:
    """64-bit DCT perceptual hash."""
    small = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small.astype(np.float32))[:8, :8].ravel()
    bits = low > np.median(low[1:])
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def candidate_pairs(emb: np.ndarray, floor: float, block: int = 1024) -> Iterator[tuple[int, int, float]]:
    """Pairs (i < j) with cosine >= floor. Exact, and needs block x N memory instead of N x N."""
    for start in range(0, len(emb), block):
        sims = emb[start : start + block] @ emb[start:].T
        for r, c in zip(*np.nonzero(sims >= floor), strict=True):
            if c > r:
                yield start + int(r), start + int(c), float(sims[r, c])


def group(emb: np.ndarray, hashes: list[int], taken: list[str | None], rules: Rules | None = None) -> list[list[int]]:
    """Indices of photos that are versions of one frame or one burst. Groups are connected components."""
    rules = rules or Rules()
    times = [datetime.fromisoformat(t).timestamp() if t else None for t in taken]
    parent = list(range(len(emb)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j, cos in candidate_pairs(emb, min(rules.same_cosine, rules.burst_cosine)):
        same = cos >= rules.same_cosine and (hashes[i] ^ hashes[j]).bit_count() <= rules.same_bits
        ti, tj = times[i], times[j]
        burst = ti is not None and tj is not None and cos >= rules.burst_cosine and abs(ti - tj) <= rules.burst_seconds
        if same or burst:
            parent[find(j)] = find(i)
    groups: dict[int, list[int]] = {}
    for i in range(len(emb)):
        groups.setdefault(find(i), []).append(i)
    return [g for g in groups.values() if len(g) > 1]
