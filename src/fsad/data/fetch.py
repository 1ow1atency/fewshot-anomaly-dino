"""Download and unpack MVTec AD from MVTec's own server, verified.

Meant to run inside a Kaggle notebook (``notebooks/kaggle_01_fetch_mvtec.ipynb``);
datasets are never downloaded to a development machine or committed.

What is checked, and what stops the fetch:

1. **Live headers.** A HEAD request reads the server's ``ETag`` and
   ``Content-Length``. Both must equal the values recorded in
   ``docs/datasets.md`` §1.6 (:data:`MVTEC_AD_ARCHIVE_MD5`,
   :data:`MVTEC_AD_ARCHIVE_BYTES`). A difference means MVTec re-uploaded the
   archive, and the recorded counts and checksums may no longer describe it:
   the fetch stops so the docs can be checked first.
2. **The archive.** Size and MD5 of the downloaded file must match
   (:func:`fsad.data.integrity.verify_mvtec_archive`). The ETag stands in for an
   MD5 because this server sets ETag = MD5 for single-part uploads, which was
   verified on another of its files (``docs/datasets.md`` §1.6). It is strong
   evidence, not a published checksum.
3. **Extraction.** ``tarfile``'s ``data`` filter refuses absolute paths,
   ``..`` components, links leaving the target and device files. The tree is
   unpacked into a temporary directory next to the target and renamed into
   place only when complete. An existing target is never overwritten.

Every request (HEAD and GET) sends :data:`USER_AGENT`, which names this project
and links its repository. MVTec's server answers HTTP 403 to Python's default
``Python-urllib/3.x`` User-Agent; it was seen on Kaggle and reproduced locally
on 2026-12-27 (issue #9). The fetch identifies itself honestly and never poses
as a browser. An HTTP error stops the fetch with the status code, the URL and
the User-Agent in the message.

The dataset licence (CC BY-NC-SA 4.0) is MVTec's; the person running the fetch
must have accepted MVTec's terms on their website first. The server does not
enforce that, so :func:`fetch_mvtec` requires the caller to say so.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from fsad import __version__
from fsad.data.expected_counts import MVTEC_AD_ARCHIVE_BYTES, MVTEC_AD_ARCHIVE_MD5
from fsad.data.integrity import verify_mvtec_archive
from fsad.data.mvtec import MVTEC_CATEGORIES
from fsad.utils.provenance import utc_now_iso

__all__ = ["MVTEC_AD_URL", "USER_AGENT", "FetchError", "download", "extract_dataset", "fetch_mvtec",
           "read_headers", "safe_extract"]

#: The archive behind MVTec's download form, as measured (docs/datasets.md §1.6).
MVTEC_AD_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz"

#: Sent on every request. Honest by design: it names the tool and links the
#: repository, so the server's operators can see who is downloading and why.
#: Never replace it with a browser string.
USER_AGENT = f"fewshot-anomaly-dino-fetch/{__version__} (+https://github.com/1ow1atency/fewshot-anomaly-dino)"

_CHUNK = 8 << 20
Opener = Callable[..., Any]


class FetchError(RuntimeError):
    """The fetch stopped: a check failed, or it would overwrite something."""


def _request(url: str, method: str) -> urllib.request.Request:
    return urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})


def _open(opener: Opener, request: urllib.request.Request) -> Any:
    """Open ``request``; an HTTP or connection error becomes a :class:`FetchError`
    that names the status, the method, the URL and the User-Agent."""
    ua = request.get_header("User-agent")
    try:
        return opener(request, timeout=60)
    except urllib.error.HTTPError as exc:
        raise FetchError(f"HTTP {exc.code} {exc.reason} for {request.get_method()} {request.full_url} "
                         f"(User-Agent: {ua!r})") from exc
    except urllib.error.URLError as exc:
        raise FetchError(f"could not reach {request.full_url} for {request.get_method()}: {exc.reason} "
                         f"(User-Agent: {ua!r})") from exc


def read_headers(url: str, *, opener: Opener = urllib.request.urlopen) -> dict[str, Any]:
    """ETag (quotes stripped), Content-Length and Last-Modified from a HEAD request."""
    with _open(opener, _request(url, "HEAD")) as resp:
        h = resp.headers
        length = h.get("Content-Length")
        return {"etag": (h.get("ETag") or "").strip('"') or None,
                "content_length": int(length) if length is not None else None,
                "last_modified": h.get("Last-Modified")}


def download(url: str, dest: Path, *, expected_bytes: int, opener: Opener = urllib.request.urlopen,
             progress: Callable[[int, int], None] | None = None) -> str:
    """Stream ``url`` to ``dest`` and return the MD5 of what was written.

    Written to ``dest.part`` and renamed only once the byte count matches.
    """
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest, n = hashlib.md5(), 0
    with _open(opener, _request(url, "GET")) as resp, open(part, "wb") as fh:
        while block := resp.read(_CHUNK):
            fh.write(block)
            digest.update(block)
            n += len(block)
            if progress is not None:
                progress(n, expected_bytes)
    if n != expected_bytes:
        part.unlink()
        raise FetchError(f"downloaded {n} bytes, expected {expected_bytes}")
    part.replace(dest)
    return digest.hexdigest()


def safe_extract(archive: Path, dest: Path) -> None:
    """Unpack with the ``data`` filter (no escapes, links out or device files)."""
    with tarfile.open(archive, "r:*") as tar:
        tar.extractall(dest, filter="data")


def _dataset_root(unpacked: Path) -> Path:
    """The directory holding the category folders: the unpacked directory
    itself, or its single top-level directory."""
    if any((unpacked / c).is_dir() for c in MVTEC_CATEGORIES):
        return unpacked
    entries = [p for p in unpacked.iterdir() if not p.name.startswith(".")]
    if len(entries) == 1 and entries[0].is_dir() and any((entries[0] / c).is_dir() for c in MVTEC_CATEGORIES):
        return entries[0]
    raise FetchError(f"no MVTec AD category folders found in the archive (top level: "
                     f"{sorted(p.name for p in entries)[:10]})")


def extract_dataset(archive: Path, data_root: Path, subdir: str = "mvtec_anomaly_detection") -> Path:
    """Unpack ``archive`` into ``data_root / subdir`` and return that path.

    The tree is unpacked into a hidden ``.<subdir>.partial`` directory beside
    the target and renamed into place only when complete; the partial
    directory is removed whether or not extraction succeeds. The target must
    be absent or an empty directory.
    """
    target = Path(data_root) / subdir
    if target.is_symlink() or (target.exists() and any(target.iterdir())):
        raise FetchError(f"{target} exists and is not empty; it is never overwritten")
    partial = target.parent / f".{subdir}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        safe_extract(archive, partial)
        root = _dataset_root(partial)
        if target.exists():
            target.rmdir()                               # empty, checked above
        root.replace(target)
    finally:
        if partial.exists():
            shutil.rmtree(partial)
    return target


def fetch_mvtec(
    data_root: Path,
    *,
    work_dir: Path,
    accepted_licence: bool,
    url: str = MVTEC_AD_URL,
    expected_md5: str = MVTEC_AD_ARCHIVE_MD5,
    expected_bytes: int = MVTEC_AD_ARCHIVE_BYTES,
    subdir: str = "mvtec_anomaly_detection",
    keep_archive: bool = False,
    opener: Opener = urllib.request.urlopen,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Download, verify and unpack MVTec AD into ``data_root / subdir``.

    The archive goes to ``work_dir`` (on Kaggle a scratch disk that is not
    saved as output) and is deleted afterwards unless ``keep_archive``. The
    Kaggle fetch notebook keeps it: the archive, not the extracted tree, is
    what it saves, because Kaggle keeps at most 500 output files (ADR-016).
    Returns a report of what was checked, for the notebook to save.
    """
    if not accepted_licence:
        raise FetchError(
            "MVTec AD is licensed CC BY-NC-SA 4.0 by MVTec, who ask users to accept "
            "their terms on https://www.mvtec.com/company/research/datasets/mvtec-ad "
            "before downloading. Do that first, then confirm it explicitly."
        )
    target = Path(data_root) / subdir
    if target.exists() and any(target.iterdir()):
        raise FetchError(f"{target} exists and is not empty; it is never overwritten")

    report: dict[str, Any] = {"url": url, "started_utc": utc_now_iso(),
                              "expected_md5": expected_md5, "expected_bytes": expected_bytes}
    headers = read_headers(url, opener=opener)
    report["headers"] = headers
    if headers["etag"] != expected_md5 or headers["content_length"] != expected_bytes:
        raise FetchError(
            f"the server now reports ETag {headers['etag']} and {headers['content_length']} "
            f"bytes; docs/datasets.md records {expected_md5} and {expected_bytes}. MVTec may "
            "have re-uploaded the archive: check and update the docs before fetching."
        )

    archive = Path(work_dir) / Path(url).name
    if archive.exists() and archive.stat().st_size == expected_bytes:
        report["download"] = "reused an existing archive of the expected size"
    else:
        report["download_md5"] = download(url, archive, expected_bytes=expected_bytes,
                                          opener=opener, progress=progress)
        report["download"] = "downloaded"
    check = verify_mvtec_archive(archive, expected_md5=expected_md5, expected_bytes=expected_bytes)
    report["archive_check"] = check.to_dict()
    if not check.ok:
        raise FetchError(f"archive check failed, archive kept for inspection: {check.problems}")

    extract_dataset(archive, Path(data_root), subdir)
    if not keep_archive:
        archive.unlink()
    report.update(target=str(target), archive_kept=keep_archive, finished_utc=utc_now_iso())
    return report
