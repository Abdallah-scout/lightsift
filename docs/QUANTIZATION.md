# Why int8 CLIP broke, and the fix

LightSift runs CLIP ViT-B/32 on an ordinary processor. Converting the weights from 32-bit floats to 8-bit integers makes
the download 3.6 times smaller. With the usual ONNX Runtime settings it also made search useless: the right photo was
first for 0.1% of the captions, which is chance level.

There were two separate faults. Fixing only one of them hides the other.

| Variant (`tools/quantize.py`) | Size | Image cosine | Text cosine | Recall@1 | Recall@10 |
|---|---|---|---|---|---|
| `fp32`, the original | 606 MB | 1.000 | 1.000 | 58.7% | 92.9% |
| `naive`: int8, per channel | 237 MB | 0.609 | 0.278 | 0.1% | 1.2% |
| `outlier-only`: fix 2 alone | 240 MB | 0.609 | 0.275 | 0.1% | 1.2% |
| `range-only`: fix 1 alone | 237 MB | 0.982 | 0.715 | 40.0% | 83.1% |
| `fixed`: both, plus int8 word embeddings (shipped) | 167 MB | 0.982 | 0.995 | 57.9% | 92.6% |

Cosine compares each int8 embedding with the float one for the same input; 1 is identical. Recall@k is how often the
right photo is in the first k results, for 5,000 captions over 1,000 COCO val2017 photos.

## Fault 1: 16-bit sums overflow on processors without VNNI

On AVX2, ONNX Runtime multiplies unsigned 8-bit activations by signed 8-bit weights with `VPMADDUBSW`. That instruction
adds two products into one signed 16-bit number. The largest sum is 2 x 255 x 127 = 64,770, but 16 bits hold at most
32,767, so large sums are silently cut off. Newer processors with VNNI add into 32 bits and do not have the problem, so
the same file can work on one computer and fail on another.

`reduce_range=True` stores weights in 7 bits: 2 x 255 x 64 = 32,640, which fits. The two encoders lose very little
precision from this.

## Fault 2: one activation sets the scale for all others

Dynamic quantisation picks one scale per tensor from its smallest and largest value. In the first block of the text
encoder, the start-of-text token produces an activation about 100 times larger than the 99.9th percentile. The scale
stretches to include it, and every other value is squeezed into a few of the 256 levels.

The fix leaves the two linear layers of that one MLP block in float. It costs about 3 MB.

## Making it smaller

The word embedding table is read with `Gather`, which the default settings skip. Quantising it too brings the total
from about 240 MB to 167 MB.

## Limits

- Measured on one processor (Ryzen 5 4600G: AVX2, no VNNI) with ONNX Runtime 1.32. Fault 1 does not appear with VNNI.
- Speed on this processor hardly changes: 56.7 images/s against 51.2 in float. The gain is size, not speed.
- The outlier was found in these weights. Other CLIP weights may have it elsewhere, or not at all.

## Reproduce

```
python tools/fetch_coco.py --help
python tools/export_onnx.py --weights laion2b_s34b_b79k --out models/fp32
python tools/quantize.py models/fp32 models/int8
python benchmarks/quantization.py --help
```
