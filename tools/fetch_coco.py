"""Download a fixed, seeded subset of COCO val2017 with its captions (about 160 MB kept, 250 MB downloaded).

    python tools/fetch_coco.py <out dir> [--n 1000]

Captions are CC BY 4.0. The photos belong to their Flickr authors under the licences listed by COCO; they are used
here for measurement only and are not part of this repository.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ANNOTATIONS = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    (a.out / "img").mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ANNOTATIONS) as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
        data = json.loads(z.read("annotations/captions_val2017.json"))
    captions = defaultdict(list)
    for c in data["annotations"]:
        captions[c["image_id"]].append(c["caption"].strip())
    images = sorted(data["images"], key=lambda i: i["id"])
    random.Random(7).shuffle(images)
    images = images[: a.n]
    rows = [{"file": i["file_name"], "url": i["coco_url"], "captions": captions[i["id"]][:5]} for i in images]
    (a.out / "subset.json").write_text(json.dumps(rows), "utf-8")

    def get(i: dict) -> None:
        path = a.out / "img" / i["file"]
        if not path.exists():
            path.write_bytes(urllib.request.urlopen(i["url"]).read())

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, rows))
    print(len(rows), "photos")


if __name__ == "__main__":
    main()
