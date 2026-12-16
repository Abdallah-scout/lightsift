# Benchmarks

Machine: Ryzen 5 4600G (6 cores, AVX2, no VNNI), Windows 11, processor only. Raw output: `benchmarks/results/`.
CLIP size and search quality are in [QUANTIZATION.md](QUANTIZATION.md), data sources in [DATA.md](DATA.md).

## Blur and exposure warnings

204 good photos are damaged in known ways at full size, then analysed like any other photo. 95 photos choose the
thresholds. The other 109 give the numbers below.

| Warning | Method | AUC | Precision | Recall |
|---|---|---|---|---|
| Soft | variance of the Laplacian, the usual method | 0.841 | 0.64 | 0.92 |
| Soft | same, best tiles only | 0.881 | 0.68 | 0.97 |
| Soft | **LightSift focus measure** | **0.989** | **0.95** | **0.94** |
| Dark | median brightness | 0.950 | 0.75 | 0.96 |
| Dark | **75th percentile of the brightest channel** | **0.982** | **0.89** | **0.91** |
| Blown highlights | 25th percentile | 0.853 | 0.72 | 0.66 |
| Blown highlights | **share of pixels with all channels at 250 or more** | **0.989** | **0.995** | **0.92** |

Share of photos flagged as soft, by damage. The first four rows should be low, the others high:

| Damage | Laplacian variance | LightSift |
|---|---|---|
| none | 11% | 3% |
| sharp subject, blurred background | 62% | 7% |
| 3 stops too dark | 67% | 4% |
| 4 stops too dark | 94% | 3% |
| out of focus, 3 px | 84% | 75% |
| out of focus, 5 px | 100% | 99% |
| camera shake, 13 px | 75% | 96% |
| camera shake, 25 px | 99% | 97% |

The usual method mostly measures contrast, so it flags dark photos and portraits with a blurred background.

### What these numbers do not say

- The damage is synthetic. Real missed focus and real shake are less regular, so expect lower numbers on your photos.
- Slight blur (3 px on photos 1,920 px wide) is missed one time in four.
- Drawings, logos and other pictures with plain surfaces can be flagged as soft although they are sharp.
- The measure sees the sharpest part of the frame. If the background is sharp and the face is not, nothing is flagged.

## Duplicates

204 photos, each with five changed copies. Photo pairs in the same group are compared with the true pairs:
precision 0.976, recall 0.797.

| Copy | Found |
|---|---|
| half size | 100% |
| JPEG quality 35 | 99.5% |
| 1.3 x brighter | 100% |
| 4% cropped from every side | 90.7% |
| black and white | 47.5% |

## Speed

| | |
|---|---|
| First scan, 204 photos 1,920 px wide | 26.3 photos/s, 721 MB peak memory |
| Second scan, nothing changed | 0.34 s |
| Text search, median | 16.2 ms, mostly the text encoder |
| Finding the best of 100,000 simulated photos | 8.8 ms |

Files straight from a camera are larger and slower to decode, so a first scan of those will be slower.

## Reproduce

```
python tools/fetch_commons.py data/commons
python benchmarks/detectors.py data/commons --json detectors.json
python benchmarks/pipeline.py data/commons --home ~/.lightsift --json pipeline.json
```

Commons search results change over time, so a new download will not hold exactly the same photos.
