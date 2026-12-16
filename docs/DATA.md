# Data used here

No photo from a private library was used for measuring, tuning or screenshots.

| Data | Used for | Licence | In this repository? |
|---|---|---|---|
| 204 photos from Wikimedia Commons marked as quality or featured images | blur, exposure and duplicate benchmarks; demo library and screenshots | CC0 or public domain, see [photo-credits.csv](photo-credits.csv) | only inside `docs/images/` |
| 1,000 photos of COCO val2017 with 5,000 captions, fixed random seed | text search benchmark | captions CC BY 4.0; photos stay under their Flickr licences | no, `tools/fetch_coco.py` downloads them |
| 21 camera RAW files from raw.pixls.us | manual check, [RAW.md](RAW.md) | CC0 | no |
| Generated pictures | unit and browser tests | part of this code | made when the tests run |

The demo library is the Commons set plus damaged copies (blurred, darkened, cropped), made by `tools/make_demo.py`.
