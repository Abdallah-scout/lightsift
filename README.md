# LightSift

Local photo culling and search: measured sharpness, exposure and duplicate checks, and text search with an int8 CLIP model. Originals are opened read-only and nothing is uploaded.

**Status: work in progress, not released.** `lightsift fetch-model` does not work yet, because the model files are not published.

## Measured results
Raw numbers: `benchmarks/results/`. Machine: Ryzen 5 4600G (AVX2, no VNNI), CPU only.

| CLIP ViT-B/32, 1,000 COCO photos, 5 captions each | Size | Recall@1 | Recall@10 |
|---|---|---|---|
| Full precision | 606 MB | 58.7% | 92.9% |
| Usual int8 settings (per channel) | 237 MB | 0.1% | 1.2% |
| + 7-bit weights (`reduce_range`) | 237 MB | 40.0% | 83.1% |
| + first text MLP block left in float, int8 embeddings (shipped) | 167 MB | 57.9% | 92.6% |

| Blur detector, 109 held-out photos with synthetic blur | AUC | Precision | Recall |
|---|---|---|---|
| Variance of the Laplacian | 0.841 | 0.64 | 0.92 |
| LightSift focus measure | 0.989 | 0.95 | 0.94 |

Limits: the blur is synthetic, so real missed focus will be harder. Pictures without surface texture can be flagged as soft. Black-and-white copies are found as duplicates only about half of the time.

## Develop
```
uv venv && uv pip install -e ".[raw]" httpx mypy psutil pytest ruff
cd frontend && npm install && npm run build && cd ..
pytest
lightsift scan <folder>
lightsift serve
```
Built with the help of Claude Code. License: Apache-2.0.
