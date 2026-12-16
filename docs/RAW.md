# Camera RAW files

LightSift reads the JPEG preview that the camera stores inside the RAW file. If there is none, or it is smaller than the
1024 px that the measurements are defined at, the RAW data is developed at half size with LibRaw.

Tried by hand on 21 CC0 files from [raw.pixls.us](https://raw.pixls.us). The files are not in this repository.

| Format | Cameras | Result |
|---|---|---|
| CR3 | Canon EOS 90D | read from preview |
| CR2 | Canon EOS 40D, EOS 350D (portrait) | read from preview |
| NEF | Nikon D70, D70s | read from preview |
| ARW | Sony ILCE-7S, DSLR-A450 (portrait) | read from preview |
| RAF | Fujifilm X-S10 | read from preview |
| RW2 | Panasonic DMC-LX7 | read from preview |
| ORF | Olympus E-M5 | read from preview |
| DNG | Pentax K-r, Samsung GX10 | read from preview |
| DNG | iPhone 6s Plus, Pixel 4 XL, Xiaomi MI 8, Ricoh GR, Leica M8, OnePlus One | developed |
| DNG | Huawei VOG-L29, LG H850 | developed, but without date, camera and settings |
| DNG | Samsung SM-G973U | **not readable**, listed as such in the interface |

Known gaps: the width and height of some RAW files include a few pixels at the border of the sensor. The lens name is
missing when LibRaw does not know it. The quality thresholds were tuned on JPEG photos only.
