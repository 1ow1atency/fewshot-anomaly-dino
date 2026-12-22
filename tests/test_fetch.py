"""The MVTec fetch, against a fake server and a tiny archive built from the fake
dataset. No network; nothing is downloaded."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from fsad.data.fetch import FetchError, fetch_mvtec, safe_extract
from fsad.data.integrity import check_mvtec


class FakeServer:
    """Stands in for urllib.request.urlopen: HEAD gives headers, GET the bytes."""

    def __init__(self, body: bytes, *, etag: str | None = None, length: int | None = None):
        self.body, self.gets = body, 0
        self.etag = etag if etag is not None else hashlib.md5(body).hexdigest()
        self.length = length if length is not None else len(body)

    def __call__(self, request, timeout=None):
        server = self

        class Resp(io.BytesIO):
            headers = {"ETag": f'"{server.etag}"', "Content-Length": str(server.length),
                       "Last-Modified": "Fri, 27 Nov 2026 14:07:04 GMT"}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        if request.get_method() == "HEAD":
            return Resp(b"")
        self.gets += 1
        return Resp(self.body)


def _archive(root: Path, *, wrap: str | None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tar:
        for cat in sorted(p for p in root.iterdir() if p.is_dir()):
            tar.add(cat, arcname=f"{wrap}/{cat.name}" if wrap else cat.name)
    return buf.getvalue()


def _fetch(tmp_path, server, **kw):
    return fetch_mvtec(tmp_path / "data", work_dir=tmp_path / "work", accepted_licence=True,
                       url="https://example.invalid/mvtec_anomaly_detection.tar.xz",
                       expected_md5=hashlib.md5(server.body).hexdigest(),
                       expected_bytes=len(server.body), opener=server, **kw)


@pytest.mark.parametrize("wrap", [None, "mvtec_anomaly_detection"], ids=["flat", "wrapped"])
def test_fetch_verifies_unpacks_and_cleans_up(tmp_path, fake_mvtec, wrap):
    server = FakeServer(_archive(fake_mvtec.root, wrap=wrap))
    report = _fetch(tmp_path, server)
    target = tmp_path / "data" / "mvtec_anomaly_detection"
    assert report["target"] == str(target) and report["archive_check"]["ok"] is True
    assert report["download_md5"] == server.etag
    assert not (tmp_path / "work" / "mvtec_anomaly_detection.tar.xz").exists()
    assert not list((tmp_path / "data").glob(".*partial"))
    # The unpacked copy has exactly the fake dataset's files.
    got = sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
    want = sorted(p.relative_to(fake_mvtec.root).as_posix() for p in fake_mvtec.root.rglob("*")
                  if p.is_file() and p.parent != fake_mvtec.root)
    assert got == want
    assert check_mvtec(target, categories=["bottle", "grid"], expected=fake_mvtec.expected).ok


def test_licence_must_be_accepted(tmp_path, fake_mvtec):
    server = FakeServer(_archive(fake_mvtec.root, wrap=None))
    with pytest.raises(FetchError, match="accept"):
        fetch_mvtec(tmp_path / "data", work_dir=tmp_path / "work", accepted_licence=False, opener=server)
    assert server.gets == 0


@pytest.mark.parametrize("field", ["etag", "length"])
def test_changed_server_headers_stop_before_downloading(tmp_path, fake_mvtec, field):
    body = _archive(fake_mvtec.root, wrap=None)
    server = FakeServer(body, **({"etag": "0" * 32} if field == "etag" else {"length": len(body) + 1}))
    with pytest.raises(FetchError, match="re-uploaded"):
        fetch_mvtec(tmp_path / "data", work_dir=tmp_path / "work", accepted_licence=True,
                    url="https://example.invalid/a.tar.xz", expected_md5=hashlib.md5(body).hexdigest(),
                    expected_bytes=len(body), opener=server)
    assert server.gets == 0


def test_corrupt_download_is_refused_and_kept(tmp_path, fake_mvtec):
    body = _archive(fake_mvtec.root, wrap=None)
    good_md5 = hashlib.md5(body).hexdigest()
    server = FakeServer(body[:-1] + bytes([body[-1] ^ 1]), etag=good_md5)
    with pytest.raises(FetchError, match="archive check failed"):
        fetch_mvtec(tmp_path / "data", work_dir=tmp_path / "work", accepted_licence=True,
                    url="https://example.invalid/a.tar.xz", expected_md5=good_md5,
                    expected_bytes=len(body), opener=server)
    assert (tmp_path / "work" / "a.tar.xz").exists()
    assert not (tmp_path / "data" / "mvtec_anomaly_detection").exists()


def test_existing_dataset_is_never_overwritten(tmp_path, fake_mvtec):
    server = FakeServer(_archive(fake_mvtec.root, wrap=None))
    target = tmp_path / "data" / "mvtec_anomaly_detection"
    target.mkdir(parents=True)
    (target / "keep.txt").write_text("x")
    with pytest.raises(FetchError, match="never overwritten"):
        _fetch(tmp_path, server)
    assert (target / "keep.txt").read_text() == "x" and server.gets == 0


def test_existing_archive_of_the_right_size_is_reused(tmp_path, fake_mvtec):
    server = FakeServer(_archive(fake_mvtec.root, wrap=None))
    work = tmp_path / "work"
    work.mkdir()
    (work / "mvtec_anomaly_detection.tar.xz").write_bytes(server.body)
    report = _fetch(tmp_path, server, keep_archive=True)
    assert server.gets == 0 and report["download"].startswith("reused")
    assert (work / "mvtec_anomaly_detection.tar.xz").exists()


def test_path_traversal_is_refused(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tar:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    archive = tmp_path / "evil.tar.xz"
    archive.write_bytes(buf.getvalue())
    with pytest.raises(tarfile.FilterError):
        safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_script_refuses_without_licence_acceptance(tmp_path, capsys):
    import importlib.util

    from fsad.utils.provenance import repo_root

    spec = importlib.util.spec_from_file_location("fetch_mvtec", repo_root() / "scripts" / "fetch_mvtec.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--data-root", str(tmp_path / "d"), "--work-dir", str(tmp_path / "w"),
                     "--mvtec-licence-accepted", "no"]) == 1
    assert "accept" in capsys.readouterr().err
