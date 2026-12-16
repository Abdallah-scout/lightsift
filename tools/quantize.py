"""Build the int8 CLIP models, including the broken ones that docs/QUANTIZATION.md explains.

    python tools/export_onnx.py --weights laion2b_s34b_b79k --out models/fp32     (needs torch, open_clip_torch)
    python tools/quantize.py models/fp32 models/int8                              (needs onnx, sympy)

"fixed" is the pair that LightSift ships.
"""

from __future__ import annotations

import sys
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

# In the first text block the start token produces one activation about 100 times larger than the 99.9th percentile.
# Dynamic quantisation uses one scale per tensor, so that value squeezes all others into a few levels.
OUTLIERS = [f"/transformer/resblocks.0/mlp/{layer}/MatMul" for layer in ("c_proj", "c_fc")]

VARIANTS: dict[str, dict] = {
    "naive": {"reduce_range": False},
    "outlier-only": {"reduce_range": False, "nodes_to_exclude": OUTLIERS},
    "range-only": {"reduce_range": True},
    "fixed": {"reduce_range": True, "nodes_to_exclude": OUTLIERS, "embeddings": True},
}


def main(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for side in ("image", "text"):
        model = next(src.glob(f"*_{side}.onnx"))
        pre = out / f"{side}-pre.onnx"
        quant_pre_process(str(model), str(pre), skip_symbolic_shape=True)
        for name, options in VARIANTS.items():
            kw = dict(options)
            ops = ["MatMul", "Gemm"] + (["Gather"] if kw.pop("embeddings", False) and side == "text" else [])
            dst = out / f"{side}-{name}.onnx"
            quantize_dynamic(
                str(pre), str(dst), op_types_to_quantize=ops, per_channel=True, weight_type=QuantType.QInt8, **kw
            )
            print(f"{dst.name}: {dst.stat().st_size / 1e6:.0f} MB", flush=True)
        pre.unlink()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
