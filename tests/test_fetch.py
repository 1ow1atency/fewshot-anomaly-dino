"""The MVTec fetch, against a fake server and a tiny archive built from the fake
dataset. No network; nothing is downloaded, except that one test HEADs the
official URL when FSAD_NETWORK_TESTS=1."""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import pytest

from fsad.data.expected_counts import MVTEC_AD_ARCHIVE_BYTES, MVTEC_AD_ARCHIVE_MD5
from fsad.data.fetch import MVTEC_AD_URL, USER_AGENT, FetchError, fetch_mvtec, read_headers, safe_extract
from fsad.data.integrity import check_mvtec


class FakeServer:
    """Stands in for urllib.request.urlopen: HEAD gives headers, GET the bytes."""

    def __init__(self, body: bytes, *, etag: str | None = None, length: int | None = None):
        self.body, self.gets, self.requests = body, 0, []
        self.etag = etag if etag is not None else hashlib.md5(body).hexdigest()
        self.length = length if length is not None else len(body)

    def __call__(self, request, timeout=None):
        server = self
        self.requests.append(request)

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


def test_every_request_sends_the_project_user_agent(tmp_path, fake_mvtec):
    """MVTec's server returns 403 to Python's default User-Agent (issue #9)."""
    server = FakeServer(_archive(fake_mvtec.root, wrap=None))
    _fetch(tmp_path, server)
    methods = [r.get_method() for r in server.requests]
    assert methods == ["HEAD", "GET"]
    for r in server.requests:
        assert r.get_header("User-agent") == USER_AGENT


def test_user_agent_is_honest():
    assert USER_AGENT.startswith("fewshot-anomaly-dino-fetch/")
    assert "github.com/1ow1atency/fewshot-anomaly-dino" in USER_AGENT
    assert "Mozilla" not in USER_AGENT and "Python-urllib" not in USER_AGENT


@pytest.mark.parametrize("method", ["HEAD", "GET"])
def test_http_errors_name_status_url_and_user_agent(tmp_path, fake_mvtec, method):
    body = _archive(fake_mvtec.root, wrap=None)
    ok = FakeServer(body)

    def server(request, timeout=None):
        if request.get_method() == method:
            raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", Message(), None)
        return ok(request, timeout)

    server.body = body
    with pytest.raises(FetchError) as info:
        _fetch(tmp_path, server)
    msg = str(info.value)
    assert "HTTP 403 Forbidden" in msg and f"{method} https://example.invalid/" in msg
    assert repr(USER_AGENT) in msg


def test_connection_errors_name_url_and_user_agent():
    def server(request, timeout=None):
        raise urllib.error.URLError("name resolution failed")

    with pytest.raises(FetchError, match="could not reach https://example.invalid/x for HEAD") as info:
        read_headers("https://example.invalid/x", opener=server)
    assert repr(USER_AGENT) in str(info.value)


@pytest.mark.skipif(os.environ.get("FSAD_NETWORK_TESTS") != "1",
                    reason="set FSAD_NETWORK_TESTS=1 to HEAD the official MVTec AD URL")
def test_official_server_accepts_our_user_agent():
    """A HEAD request only; nothing is downloaded. Size and ETag must be the
    values recorded in docs/datasets.md §1.6 (fsad.data.expected_counts)."""
    headers = read_headers(MVTEC_AD_URL)                     # raises FetchError on 403
    assert headers["content_length"] == MVTEC_AD_ARCHIVE_BYTES == 5264982680
    assert headers["etag"] == MVTEC_AD_ARCHIVE_MD5 == "eefca59f2cede9c3fc5b6befbfec275e"


def test_recorded_archive_values_match_the_docs():
    text = (Path(__file__).resolve().parents[1] / "docs" / "datasets.md").read_text()
    assert f"{MVTEC_AD_ARCHIVE_BYTES:,}" in text or str(MVTEC_AD_ARCHIVE_BYTES) in text
    assert MVTEC_AD_ARCHIVE_MD5 in text
