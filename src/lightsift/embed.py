"""Embedding models behind one small interface, so the rest of the app does not know which model runs."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .tokenizer import ClipTokenizer

_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
_CARD = Path(__file__).parent / "resources" / "model.json"


class Embedder(Protocol):
    """Maps images and text into one space where the dot product is the similarity."""

    name: str
    dim: int

    def images(self, rgbs: list[np.ndarray]) -> np.ndarray: ...
    def texts(self, texts: list[str]) -> np.ndarray: ...


def data_dir() -> Path:
    env = os.environ.get("LIGHTSIFT_HOME")
    return Path(env) if env else Path.home() / ".lightsift"


def clip_input(rgb: np.ndarray, size: int = 224) -> np.ndarray:
    """Shortest side to `size`, centre crop, normalise; CHW float32."""
    h, w = rgb.shape[:2]
    s = size / min(h, w)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y, x = (nh - size) // 2, (nw - size) // 2
    crop = small[y : y + size, x : x + size].astype(np.float32) / 255.0
    return ((crop - _MEAN) / _STD).transpose(2, 0, 1)


def _unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


class OnnxClip:
    """CLIP ViT-B/32 (LAION-2B weights) on ONNX Runtime. Uses a GPU provider when one is installed."""

    dim = 512

    def __init__(self, image_model: Path, text_model: Path, threads: int = 0, cpu_only: bool = False):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        wanted = [] if cpu_only else ["CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"]
        providers = [p for p in wanted if p in ort.get_available_providers()] + ["CPUExecutionProvider"]
        if "DmlExecutionProvider" in providers:
            opts.enable_mem_pattern = False  # required by DirectML
        self._image = ort.InferenceSession(str(image_model), opts, providers=providers)
        self._text = ort.InferenceSession(str(text_model), opts, providers=providers)
        self.provider = self._image.get_providers()[0]
        self.name = image_model.stem
        self._tokenize = ClipTokenizer()

    def images(self, rgbs: list[np.ndarray]) -> np.ndarray:
        x = np.stack([clip_input(r) for r in rgbs])
        return _unit(self._image.run(None, {"pixel_values": x})[0])

    def texts(self, texts: list[str]) -> np.ndarray:
        return _unit(self._text.run(None, {"input_ids": self._tokenize(texts)})[0])


class ColorEmbedder:
    """Colour layout only, no learned model. Lets the app and its tests run before the weights are downloaded.
    Similar-looking photos match; text queries cannot work and say so."""

    name, dim = "colour-layout", 48

    def images(self, rgbs: list[np.ndarray]) -> np.ndarray:
        small = [cv2.resize(r, (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for r in rgbs]
        return _unit(np.stack(small) - 127.5 + 1e-3)

    def texts(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError("text search needs the CLIP model: run `lightsift fetch-model`")


def model_paths(root: Path | None = None) -> dict[str, Path]:
    card = json.loads(_CARD.read_text("utf-8"))
    base = (root or data_dir()) / "models"
    return {side: base / f["name"] for side, f in card["files"].items()}


def fetch_model(root: Path | None = None, progress: Callable[[str, int], None] | None = None) -> dict[str, Path]:
    """Download the weights. A file is only moved into place after its SHA-256 matches the pinned value."""
    card = json.loads(_CARD.read_text("utf-8"))
    paths = model_paths(root)
    for side, path in paths.items():
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part, digest, done = path.with_suffix(".part"), hashlib.sha256(), 0
        with urllib.request.urlopen(card["base_url"] + path.name, timeout=60) as r, open(part, "wb") as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress:
                    progress(path.name, done)
        if digest.hexdigest() != card["files"][side]["sha256"]:
            part.unlink()
            raise RuntimeError(f"checksum mismatch for {path.name}; the download was discarded")
        part.replace(path)
    return paths


def load_embedder(root: Path | None = None, cpu_only: bool = False) -> Embedder:
    paths = model_paths(root)
    if all(p.exists() for p in paths.values()):
        return OnnxClip(paths["image"], paths["text"], cpu_only=cpu_only)
    return ColorEmbedder()
