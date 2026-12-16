from __future__ import annotations

import csv
import io
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lightsift import cli, embed, export
from lightsift.api import create_app
from lightsift.library import Library


@pytest.fixture
def client(lib: Library):
    with TestClient(create_app(lib), base_url="http://127.0.0.1") as c:
        yield c


@pytest.fixture
def scanned(client: TestClient, photos: Path) -> TestClient:
    assert client.post("/api/scan", json={"folder": str(photos)}).status_code == 202
    for _ in range(200):
        if client.get("/api/status").json()["progress"]["state"] == "done":
            return client
        time.sleep(0.05)
    raise AssertionError("scan did not finish")


def test_photos_and_images(scanned: TestClient):
    rows = scanned.get("/api/photos").json()
    assert len(rows) == 4
    r = scanned.get(f"/api/photos/{rows[0]['id']}/image")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
    assert b"Exif" not in r.content  # previews carry no metadata, so no position either
    for size, limit in ((480, 480), (1600, 900)):  # the sizes the interface asks for; small photos are not enlarged
        big = scanned.get(f"/api/photos/{rows[0]['id']}/image?size={size}")
        assert big.status_code == 200 and max(Image.open(io.BytesIO(big.content)).size) <= limit
    assert scanned.get(f"/api/photos/{rows[0]['id']}/image?size=99999").status_code == 422
    assert scanned.get("/api/photos/999/image").status_code == 404


def test_missing_file_is_gone(scanned: TestClient, photos: Path):
    row = next(r for r in scanned.get("/api/photos").json() if r["name"] == "b.jpg")
    (photos / "b.jpg").unlink()
    assert scanned.get(f"/api/photos/{row['id']}/image").status_code == 410


def test_marks(scanned: TestClient):
    i = scanned.get("/api/photos").json()[0]["id"]
    scanned.post("/api/mark", json={"ids": [i], "mark": "pick"})
    assert {r["id"]: r["mark"] for r in scanned.get("/api/photos").json()}[i] == "pick"
    scanned.post("/api/mark", json={"ids": [i], "mark": None})
    assert {r["id"]: r["mark"] for r in scanned.get("/api/photos").json()}[i] is None
    assert scanned.post("/api/mark", json={"ids": [i], "mark": "delete"}).status_code == 422


def test_exports(scanned: TestClient):
    ids = [r["id"] for r in scanned.get("/api/photos").json()]
    r = scanned.post("/api/export", json={"ids": ids, "format": "csv"})
    assert len(list(csv.DictReader(io.StringIO(r.content.decode("utf-8-sig"))))) == 4
    assert scanned.post("/api/export", json={"ids": ids, "format": "sheet"}).content[:4] == b"%PDF"
    assert len(scanned.post("/api/export", json={"ids": ids[:1], "format": "json"}).json()) == 1


def test_csv_cells_cannot_be_formulas():
    assert export._safe_cell("=HYPERLINK(1)") == "'=HYPERLINK(1)"
    assert export._safe_cell(-1.5) == -1.5


def test_other_sites_and_hosts_are_refused(client: TestClient):
    assert client.get("/api/status", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/api/status", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert (
        client.post("/api/scan", content='{"folder":"C:/"}', headers={"Content-Type": "text/plain"}).status_code == 422
    )


def test_bad_input(client: TestClient):
    assert client.post("/api/scan", json={"folder": "relative/path"}).status_code == 422
    assert client.get("/api/search", params={"q": " "}).status_code == 422
    assert client.get("/api/search", params={"q": "dog"}).status_code == 409


def test_cli(photos: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    home = ["--home", str(tmp_path / "cli")]
    assert cli.main([*home, "scan", str(photos)]) == 0
    assert "4 photos" in capsys.readouterr().out
    out = tmp_path / "r.csv"
    assert cli.main([*home, "export", str(out)]) == 0 and out.exists()
    assert cli.main([*home, "export", str(out)]) == 2  # never overwrites
    assert cli.main([*home, "export", str(tmp_path / "r.xyz")]) == 1
    assert cli.main([*home, "search", "dog"]) == 1


def test_model_download_is_verified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(embed.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"not the model"))
    with pytest.raises(RuntimeError, match="checksum"):
        embed.fetch_model(tmp_path)
    assert list((tmp_path / "models").iterdir()) == []
