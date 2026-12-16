# Design

```mermaid
flowchart LR
  F[Photo folder<br/>read-only] --> D[imaging.py<br/>decode, EXIF, RAW preview]
  D --> Q[quality.py<br/>focus, exposure]
  D --> H[similarity.py<br/>perceptual hash]
  D --> E[embed.py<br/>CLIP int8]
  Q & H & E --> S[(store.py<br/>SQLite)]
  S --> L[library.py<br/>scan, group, search]
  L --> A[api.py<br/>127.0.0.1 only]
  L --> C[cli.py]
  A --> W[Web interface<br/>React]
  L --> X[export.py<br/>CSV, JSON, PDF]
```

Read `library.py` first. It connects everything else.

## Decisions

**Warnings, never deletion.** The measurements can be wrong, so they only add a label. No code path writes to, moves or
deletes a photo. Picks and rejects are stored in LightSift's own database.

**A scan can stop at any time.** Photos are decoded by a pool of threads, embedded in batches of 16 and saved per batch.
A crash loses at most one batch, and the next scan skips every file whose size, date and model are unchanged. The
waiting queue is limited, so memory does not grow with the library.

**Exact search, no vector database.** Comparing a query with 100,000 stored vectors takes 8.8 ms. An approximate index
would add a dependency and miss results to save time nobody notices.

**Two signals for duplicates.** CLIP alone groups different photos of the same subject. A perceptual hash alone breaks on
crops. A pair counts as one frame when both agree, or as a burst when CLIP is very close and the photos were taken within
15 seconds. Groups are joined pairs (union-find), so a long chain of small changes can end up in one group.

**Focus as a ratio.** Blur the photo again and see how much edge energy is lost: sharp edges lose a lot, soft edges little.
A ratio ignores contrast and brightness. The measure takes the best few tiles for each of eight directions, then the worst
direction, because camera shake only destroys detail along its path.

**A small interface for models.** `Embedder` has two methods, `images` and `texts`. CLIP is one implementation. The other
only compares colours and needs no download: the tests use it, and the app works without search until the model is there.

## Security

A server on your own computer can still be reached by web pages you visit. So LightSift:

- listens on 127.0.0.1 and refuses other host names, which stops DNS rebinding;
- refuses requests that a browser marks as coming from another site;
- serves photos by database id, never by a path from the request;
- checks the SHA-256 of the downloaded model against a value stored in the code;
- escapes CSV cells that a spreadsheet would run as a formula;
- stores only whether a photo has GPS data, not where it was taken.

Anything already running under your user account can use the server. There is no login.
