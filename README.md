<img src="frontend/public/mark.svg" width="56" alt="">

# LightSift

[![CI](https://github.com/Abdallah-scout/lightsift/actions/workflows/ci.yml/badge.svg)](https://github.com/Abdallah-scout/lightsift/actions/workflows/ci.yml)

Sort a large photo shoot on your own computer. LightSift finds blurred and badly exposed photos, groups similar shots,
and lets you search by description. Photos are never uploaded, changed or deleted.

![Picking the sharpest of three similar shots, then searching for "a lighthouse by the sea"](docs/images/demo.gif)

## What it does

- **Checks each photo** for blur, camera shake, darkness and blown highlights, and shows the measured values.
- **Groups similar shots** and suggests which to keep.
- **Searches by text**, such as "boats at sunset", with a CLIP model that runs on the processor.
- **Works from the keyboard**: arrows to move, `P` pick, `X` reject, `Z` undo, `Space` large view.
- **Exports** your picks as CSV, JSON or a PDF contact sheet.
- **Reads** JPEG, PNG, TIFF, WebP and [RAW files from eight formats](docs/RAW.md).

## Install

Needs Python 3.11 or newer. Download the `.whl` file from the
[latest release](https://github.com/Abdallah-scout/lightsift/releases), then:

```
pip install "lightsift-0.1.0-py3-none-any.whl[raw]"
lightsift fetch-model          # 167 MB, once; needed for text search
lightsift serve                # then open http://127.0.0.1:8420
```

Without the web interface: `lightsift scan <folder>`, `lightsift search "a dog on a beach"`, `lightsift export picks.csv --picks`.

## The interesting part

**Making CLIP small broke it, for two reasons at once.** The usual int8 conversion left search at chance level on this
processor. One cause is a 16-bit overflow in AVX2, the other is a single extreme activation in the text encoder.
Fixing one alone is not enough. [How it was found and fixed](docs/QUANTIZATION.md)

| CLIP ViT-B/32, 1,000 COCO photos | Size | Right photo first | In the first 10 |
|---|---|---|---|
| Original | 606 MB | 58.7% | 92.9% |
| Usual int8 settings | 237 MB | 0.1% | 1.2% |
| LightSift | 167 MB | 57.9% | 92.6% |

**The usual blur check mostly measures contrast.** It flagged 62% of sharp photos with a blurred background. LightSift's
measure flagged 7%. [All benchmarks](docs/BENCHMARKS.md)

| 109 photos not used for tuning | AUC | Precision | Recall |
|---|---|---|---|
| Variance of the Laplacian | 0.841 | 0.64 | 0.92 |
| LightSift | 0.989 | 0.95 | 0.94 |

## Limits

- The blur in the benchmark is synthetic. Real missed focus is harder, so treat a warning as "look at this one".
- A sharp background hides a blurred face, because the sharpest part of the frame counts.
- Black-and-white copies are recognised as duplicates only about half of the time.
- Search works in English and shares the biases of its training data (LAION-2B). Subject labels are guesses.
- Used by hand on Windows only. The automated tests also pass on Linux and macOS.
- GPU support is in the code but has not been tested.

## Next

- Focus measured on faces, not only on the whole frame
- Photo descriptions from a local model
- Writing picks to XMP files for Lightroom and darktable

## Develop

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and tests, and [docs/DESIGN.md](docs/DESIGN.md) for how it is built.

Made by Abdallah Djarraya, with Claude Code as a coding assistant. Licence: [Apache-2.0](LICENSE). Included third-party work:
[THIRD_PARTY.md](THIRD_PARTY.md). Photos in the images above are CC0 or public domain: [credits](docs/photo-credits.csv).
