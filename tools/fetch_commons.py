"""Download CC0 / public-domain photographs from Wikimedia Commons with a licence manifest.

    python tools/fetch_commons.py <out dir> [--per-topic 20]

Used for the detector benchmark and the demo library. Every file's source page, author and licence is
written to manifest.json. Only CC0 and public-domain files that Commons marks as quality/featured are taken.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "lightsift-benchmark/0.1 (dataset fetcher)"}
TOPICS = [
    "landscape",
    "mountain",
    "sea coast",
    "city night",
    "architecture",
    "church interior",
    "bridge",
    "food",
    "flower",
    "bird",
    "mammal",
    "insect",
    "train",
    "boat",
    "car",
    "forest",
    "desert",
    "snow",
    "market street",
    "lighthouse",
]
FREE = re.compile(r"^(cc0|public domain|pd)", re.I)


def get(url: str) -> bytes:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503):
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"rate limited: {url}")


def search(topic: str, width: int) -> list[dict]:
    q = (
        f'{topic} filemime:image/jpeg incategory:"Quality images|Featured pictures on Wikimedia Commons" '
        f'incategory:"CC-Zero|PD-self"'
    )
    params = dict(
        action="query",
        format="json",
        generator="search",
        gsrsearch=q,
        gsrnamespace=6,
        gsrlimit=50,
        prop="imageinfo",
        iiprop="url|size|extmetadata",
        iiurlwidth=width,
    )
    for attempt in range(6):  # under load the API answers 200 with an "error" object or an empty result
        reply = json.loads(get(API + "?" + urllib.parse.urlencode(params)))
        pages = reply.get("query", {}).get("pages", {})
        if pages:
            break
        print("  retry", topic, str(reply)[:160], flush=True)
        time.sleep(4 * (attempt + 1))
    return sorted(pages.values(), key=lambda p: p["index"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--per-topic", type=int, default=20)
    ap.add_argument("--width", type=int, default=1920)
    a = ap.parse_args()
    (a.out / "img").mkdir(parents=True, exist_ok=True)
    path = a.out / "manifest.json"
    rows = json.loads(path.read_text("utf-8")) if path.exists() else []
    seen = {r["title"] for r in rows}
    for topic in TOPICS:
        n = sum(r["topic"] == topic for r in rows)
        for page in search(topic, a.width):
            info = page["imageinfo"][0]
            meta = info["extmetadata"]
            lic = meta.get("LicenseShortName", {}).get("value", "")
            if n >= a.per_topic or page["title"] in seen or not FREE.match(lic) or info["width"] < a.width:
                continue
            name = f"{page['pageid']}.jpg"
            (a.out / "img" / name).write_bytes(get(info["thumburl"]))
            author = re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip()
            rows.append(
                dict(
                    file=name, topic=topic, title=page["title"], page=info["descriptionurl"], author=author, license=lic
                )
            )
            seen.add(page["title"])
            n += 1
            path.write_text(json.dumps(rows, indent=1, ensure_ascii=False), "utf-8")
            time.sleep(0.3)
        print(topic, n, flush=True)
    print(len(rows), "images")


if __name__ == "__main__":
    main()
