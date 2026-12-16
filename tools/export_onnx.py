"""Export the OpenCLIP image and text encoders to ONNX, so the shipped app needs no PyTorch.

    python tools/export_onnx.py --weights <open_clip .safetensors> --out models/

Outputs (L2-normalised embeddings are computed inside the graph):
    clip_<tag>_image.onnx   input  pixel_values float32 [N,3,224,224] (already mean/std normalised)
                            output image_embeds float32 [N,D]
    clip_<tag>_text.onnx    input  input_ids int64 [N,77]  ->  output text_embeds float32 [N,D]
    clip_<tag>_image_fp16.onnx / _text_fp16.onnx   half-precision weights (float32 inputs/outputs)
    clip_<tag>.json         model card: architecture, preprocessing, SHA-256 of every file
Run only at build time (CI or a developer PC). Licence of the default weights: MIT (LAION / OpenCLIP).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


class ImageEncoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        f = self.model.encode_image(pixel_values)
        return f / f.norm(dim=-1, keepdim=True)


class TextEncoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        f = self.model.encode_text(input_ids)
        return f / f.norm(dim=-1, keepdim=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export(module, example, path: Path, in_name: str, out_name: str, opset: int) -> None:
    kw = dict(
        input_names=[in_name],
        output_names=[out_name],
        opset_version=opset,
        dynamic_axes={in_name: {0: "batch"}, out_name: {0: "batch"}},
    )
    try:  # the classic TorchScript exporter is the most reliable for CLIP graphs
        torch.onnx.export(module, (example,), str(path), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(module, (example,), str(path), **kw)


def to_fp16(src: Path, dst: Path) -> None:
    import onnx
    from onnxconverter_common import float16

    m = onnx.load(str(src))
    # keep float32 inputs/outputs and the numerically sensitive ops in float32
    m16 = float16.convert_float_to_float16(
        m,
        keep_io_types=True,
        op_block_list=["LayerNormalization", "ReduceL2", "Div", "Sqrt", "ReduceMean", "Pow", "Softmax"],
    )
    onnx.save(m16, str(dst))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="ViT-B-32")
    ap.add_argument("--weights", required=True, help="open_clip .safetensors/.bin, or a pretrained tag")
    ap.add_argument("--tag", default="vitb32_laion2b")
    ap.add_argument("--out", default="models")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    import open_clip

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, _, _ = open_clip.create_model_and_transforms(a.arch, pretrained=a.weights, device="cpu")
    model.eval()
    tok = open_clip.get_tokenizer(a.arch)
    files = {}
    with torch.inference_mode(False), torch.no_grad():
        img = out / f"clip_{a.tag}_image.onnx"
        export(ImageEncoder(model), torch.randn(2, 3, 224, 224), img, "pixel_values", "image_embeds", a.opset)
        txt = out / f"clip_{a.tag}_text.onnx"
        export(TextEncoder(model), tok(["a photo", "a cat"]), txt, "input_ids", "text_embeds", a.opset)
    files["image"], files["text"] = img.name, txt.name
    for k, p in (("image_fp16", img), ("text_fp16", txt)):
        dst = p.with_name(p.stem + "_fp16.onnx")
        to_fp16(p, dst)
        files[k] = dst.name
    card = {
        "arch": a.arch,
        "weights": Path(a.weights).name,
        "tag": a.tag,
        "dim": int(model.visual.output_dim),
        "image_size": 224,
        "mean": [0.48145466, 0.4578275, 0.40821073],
        "std": [0.26862954, 0.26130258, 0.27577711],
        "resize": "shortest side to 224 (bicubic), centre crop 224",
        "context_length": 77,
        "logit_scale": 100.0,
        "license": "MIT (OpenCLIP code and LAION-2B ViT-B/32 weights)",
        "files": {
            k: {"name": v, "sha256": sha256(out / v), "bytes": (out / v).stat().st_size} for k, v in files.items()
        },
    }
    (out / f"clip_{a.tag}.json").write_text(json.dumps(card, indent=2))
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
