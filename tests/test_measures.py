from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rawpy
from PIL import Image, ImageEnhance, ImageFilter

from conftest import save, scene
from lightsift import imaging, quality, similarity
from lightsift.tokenizer import ClipTokenizer


def flags(im: Image.Image) -> list[str]:
    return quality.flags(quality.measure(np.asarray(im)))


def test_sharp_scene_has_no_flags():
    assert flags(scene(1)) == []


def test_known_limit_shapes_without_texture_look_soft():
    """Documented in docs/BENCHMARKS.md: a drawing with plain surfaces has too little fine detail to judge."""
    assert flags(scene(1, texture=0)) == ["soft"]


def test_blur_is_flagged():
    assert flags(scene(1).filter(ImageFilter.GaussianBlur(4))) == ["soft"]


@pytest.mark.parametrize("axis", [0, 1])
def test_shake_in_one_direction_is_flagged(axis: int):
    a = np.asarray(scene(1)).astype(np.float32)
    moved = np.mean([np.roll(a, i, axis) for i in range(15)], axis=0).astype(np.uint8)
    assert "soft" in flags(Image.fromarray(moved))


def test_sharp_subject_on_blurred_background_is_fine():
    im = scene(1)
    out = im.filter(ImageFilter.GaussianBlur(8))
    out.paste(im.crop((300, 150, 600, 450)), (300, 150))
    assert "soft" not in flags(out)


def test_focus_does_not_depend_on_brightness():
    im = scene(1)
    dim = ImageEnhance.Brightness(im).enhance(0.4)
    a, b = (quality.measure(np.asarray(x))["focus"] for x in (im, dim))
    assert abs(a - b) < 0.02


def test_exposure_flags():
    assert "dark" in flags(ImageEnhance.Brightness(scene(1)).enhance(0.15))
    assert "bright" in flags(Image.fromarray(np.full((600, 900, 3), 255, np.uint8)))


def test_saturated_red_is_not_dark():
    red = np.zeros((600, 900, 3), np.uint8)
    red[..., 0] = 220
    assert "dark" not in flags(Image.fromarray(red))


def test_flat_image_gives_finite_numbers():
    m = quality.measure(np.full((300, 300, 3), 128, np.uint8))
    assert all(np.isfinite(v) for v in m.values())


def test_phash_survives_resaving():
    im = scene(4)
    small = im.resize((450, 300), Image.Resampling.LANCZOS)
    a, b, other = (similarity.phash(np.asarray(x)) for x in (im, small, scene(5)))
    assert (a ^ b).bit_count() <= 4 < 10 < (a ^ other).bit_count()


def test_candidate_pairs_match_brute_force():
    rng = np.random.default_rng(0)
    e = rng.normal(size=(50, 8)).astype(np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    want = {(i, j) for i in range(50) for j in range(i + 1, 50) if e[i] @ e[j] >= 0.5}
    assert {(i, j) for i, j, _ in similarity.candidate_pairs(e, 0.5, block=7)} == want


def test_burst_needs_time_and_similarity():
    e = np.array([[1, 0], [0.95, 0.3122499]], np.float32)
    far_hashes = [0, 2**64 - 1]
    near, far = ["2026-01-01T10:00:00", "2026-01-01T10:00:05"], ["2026-01-01T10:00:00", "2026-01-01T11:00:00"]
    assert similarity.group(e, far_hashes, near) == [[0, 1]]
    assert similarity.group(e, far_hashes, far) == []
    assert similarity.group(e, far_hashes, [None, None]) == []


def test_orientation_is_applied(tmp_path: Path):
    exif = Image.Exif()
    exif[0x0112] = 6
    scene(1).save(tmp_path / "r.jpg", exif=exif)
    p = imaging.load(tmp_path / "r.jpg")
    assert (p.width, p.height) == (600, 900) and p.rgb.shape[:2] == (900, 600)


def test_large_image_is_analysed_at_fixed_size(tmp_path: Path):
    save(scene(1, (4000, 3000)), tmp_path / "big.jpg")
    p = imaging.load(tmp_path / "big.jpg")
    assert (p.width, p.height) == (4000, 3000) and max(p.rgb.shape) == imaging.ANALYSIS_SIZE


@pytest.mark.parametrize("mode", ["L", "P", "RGBA", "I;16", "CMYK"])
def test_colour_modes(tmp_path: Path, mode: str):
    im = scene(1)
    im = Image.fromarray(np.asarray(im.convert("L")).astype(np.uint16) * 257) if mode == "I;16" else im.convert(mode)
    im.save(tmp_path / "m.tif")
    rgb = imaging.load(tmp_path / "m.tif").rgb
    assert rgb.shape[2] == 3 and 20 < rgb.mean() < 235


def test_truncated_jpeg_is_reported(tmp_path: Path):
    p = save(scene(1), tmp_path / "t.jpg")
    p.write_bytes(p.read_bytes()[:3000])
    with pytest.raises(imaging.UnreadableImage):
        imaging.load(p)


def test_broken_raw_is_reported(tmp_path: Path):
    (tmp_path / "x.cr3").write_bytes(b"nope" * 100)
    with pytest.raises(imaging.UnreadableImage):
        imaging.load(tmp_path / "x.cr3")


class FakeRaw:
    """Stands in for LibRaw, so no camera files are needed. docs/RAW.md lists the real files this was tried on."""

    lens = None
    sizes = SimpleNamespace(crop_width=3000, crop_height=2000, width=3040, height=2040, flip=6)

    def __init__(self, preview: bytes | None):
        self.preview = preview

    def __enter__(self):
        return self

    def __exit__(self, *_: object):
        return None

    def extract_thumb(self):
        if self.preview is None:
            raise rawpy.LibRawNoThumbnailError
        return SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=self.preview)

    def postprocess(self, **_: object):
        return np.asarray(scene(1, (1000, 1500)))


@pytest.mark.parametrize(("preview", "developed"), [((1500, 1000), False), ((160, 100), True), (None, True)])
def test_raw_is_developed_only_without_a_usable_preview(tmp_path: Path, monkeypatch, preview, developed):
    exif = Image.Exif()
    exif[0x010F], exif[0x0110], exif[0x0112] = "Canon", "Canon EOS 90D", 6
    buf = io.BytesIO()
    scene(2, preview or (900, 600)).save(buf, "JPEG" if preview else "TIFF", exif=exif)
    monkeypatch.setattr(rawpy, "imread", lambda _: FakeRaw(buf.getvalue() if preview else None))
    (tmp_path / "x.dng").write_bytes(buf.getvalue())

    p = imaging.load(tmp_path / "x.dng")
    assert (p.width, p.height) == (2000, 3000)  # the photo, not the preview
    assert p.rgb.shape[:2] == (1024, 683)  # upright in every case
    assert p.meta["camera"] == "EOS 90D"  # the same name as in a JPEG from the same camera
    expected = scene(1, (1000, 1500)) if developed else scene(2, preview).transpose(Image.Transpose.ROTATE_270)
    diff = np.abs(p.rgb.astype(int) - np.asarray(expected.resize((683, 1024), Image.Resampling.LANCZOS)).astype(int))
    assert diff.mean() < 8


def test_raw_with_unreadable_header_is_still_developed(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(rawpy, "imread", lambda _: FakeRaw(None))
    (tmp_path / "x.cr3").write_bytes(b"a header Pillow does not know")
    p = imaging.load(tmp_path / "x.cr3")
    assert (p.width, p.height) == (2000, 3000) and p.rgb.shape[:2] == (1024, 683)
    assert p.meta["has_gps"] is None  # unknown is not the same as "no"


def test_tokenizer_known_ids():
    ids = ClipTokenizer()(["a photo of a cat", "A  Photo of a CAT "])
    assert ids[0, :8].tolist() == [49406, 320, 1125, 539, 320, 2368, 49407, 0]
    assert (ids[0] == ids[1]).all() and ids.shape == (2, 77)
    assert ClipTokenizer()(["word " * 200])[0, -1] == 49407
