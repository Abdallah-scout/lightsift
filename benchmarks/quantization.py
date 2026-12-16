"""Text-to-image retrieval with full-precision and int8 CLIP.

    python benchmarks/quantization.py <coco dir> <fp32 dir> <int8 dir> [--json out.json]

<coco dir> holds subset.json (file, captions) and img/, made by tools/fetch_coco.py. Recall@k is the share of
captions whose own photo is among the first k results.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort

from lightsift.embed import clip_input
from lightsift.imaging import load
from lightsift.tokenizer import ClipTokenizer


def run(model: Path, name: str, x: np.ndarray, batch: int) -> tuple[np.ndarray, float]:
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    session.run(None, {name: x[:batch]})  # warm-up, not timed
    start = time.perf_counter()
    out = np.concatenate([session.run(None, {name: x[i : i + batch]})[0] for i in range(0, len(x), batch)])
    return out / np.linalg.norm(out, axis=1, keepdims=True), len(x) / (time.perf_counter() - start)


def recall(text: np.ndarray, image: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    sims = text @ image.T
    rank = (sims > sims[np.arange(len(truth)), truth][:, None]).sum(axis=1)
    return {f"recall@{k}": round(float((rank < k).mean()) * 100, 1) for k in (1, 5, 10)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("coco", type=Path)
    ap.add_argument("fp32", type=Path)
    ap.add_argument("int8", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    items = json.loads((a.coco / "subset.json").read_text("utf-8"))
    with ThreadPoolExecutor() as ex:
        images = np.stack(list(ex.map(lambda i: clip_input(load(a.coco / "img" / i["file"]).rgb), items)))
    tokens = ClipTokenizer()([c for i in items for c in i["captions"]])
    truth = np.repeat(np.arange(len(items)), [len(i["captions"]) for i in items])

    pairs = {"fp32": [next(a.fp32.glob(f"*_{s}.onnx")) for s in ("image", "text")]}
    for name in ("naive", "outlier-only", "range-only", "fixed"):
        pairs[name] = [a.int8 / f"{s}-{name}.onnx" for s in ("image", "text")]
    ref: tuple[np.ndarray, np.ndarray] | None = None
    results = []
    for name, (image_model, text_model) in pairs.items():
        img, img_speed = run(image_model, "pixel_values", images, 16)
        txt, txt_speed = run(text_model, "input_ids", tokens, 64)
        ref = ref or (img, txt)
        results.append(
            {
                "variant": name,
                "size_mb": round(sum(m.stat().st_size for m in (image_model, text_model)) / 1e6),
                "image_cosine": round(float((img * ref[0]).sum(1).mean()), 4),
                "text_cosine": round(float((txt * ref[1]).sum(1).mean()), 4),
                **recall(txt, img, truth),
                "images_per_s": round(img_speed, 1),
                "texts_per_s": round(txt_speed, 1),
            }
        )
        print(json.dumps(results[-1]), flush=True)
    if a.json:
        report = {"images": len(items), "captions": len(truth), "onnxruntime": ort.__version__, "results": results}
        a.json.write_text(json.dumps(report, indent=1), "utf-8")


if __name__ == "__main__":
    main()
