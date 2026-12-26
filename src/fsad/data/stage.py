"""Move MVTec AD between Kaggle notebooks as one verified archive (ADR-016).

Kaggle keeps at most 500 files of a notebook's saved output. The extracted
MVTec AD tree has over 5,000 images and masks, so a saved tree is silently cut
off. Observed 2026-12-27: notebook 01's integrity check passed inside the
session, but Kaggle's create-dataset dialog for its output listed 500 files
and 218.95 MB.
The dataset therefore travels as the official archive, one file.

- :func:`save_archive` (notebook 01): move the downloaded archive into the
  output directory. It runs only after a passing full integrity report on the
  tree extracted in scratch, and the copy in the output is re-checked by size
  and MD5.
- :func:`stage_mvtec` (notebook 02): find the archive in the attached dataset
  (:func:`find_mvtec`), verify its size and MD5, measure what it unpacks to,
  check there is room (:func:`check_free_space`), extract it into scratch, and
  run the full integrity check. If Kaggle has unpacked the archive itself, an
  extracted tree is accepted instead. It is linked into place and gets the same
  full check, but it cannot be checked by MD5, and the report says so.

Every failure raises :class:`StageError`. Its ``report`` holds what had been
checked up to that point, so the script can save it next to the error.
"""

from __future__ import annotations

import json
import lzma
import os
import shutil
import tarfile
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from fsad.data.expected_counts import (
    MVTEC_AD_ARCHIVE_BYTES,
    MVTEC_AD_ARCHIVE_MD5,
    MVTEC_EXPECTED,
    MVTecCounts,
)
from fsad.data.fetch import MVTEC_AD_URL, FetchError, extract_dataset
from fsad.data.integrity import check_mvtec, verify_mvtec_archive
from fsad.data.mvtec import MVTEC_CATEGORIES
from fsad.utils.provenance import utc_now_iso

__all__ = [
    "ARCHIVE_NAME",
    "HEADROOM_BYTES",
    "StageError",
    "archive_footprint",
    "check_free_space",
    "find_mvtec",
    "save_archive",
    "stage_mvtec",
]

#: The official archive's file name, as served (docs/datasets.md §1.6).
ARCHIVE_NAME = MVTEC_AD_URL.rsplit("/", 1)[1]

#: Free space required beyond the measured size of the unpacked files. An
#: allowance for filesystem overhead, not a measured quantity.
HEADROOM_BYTES = 512 << 20

_BLOCK = 4096          # files are charged in whole 4 KiB blocks when estimating disk use
_MAX_DEPTH = 6         # how deep find_mvtec looks below the search root
_GB = 1e9

DiskUsage = Callable[[Path], Any]


class StageError(RuntimeError):
    """Staging stopped. ``report`` holds what had been checked so far."""

    def __init__(self, message: str, report: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.report = dict(report or {})


# ------------------------------------------------------------------ finding

def _is_mvtec_tree(directory: Path) -> bool:
    return any((directory / c / "train").is_dir() for c in MVTEC_CATEGORIES)


def find_mvtec(search_root: Path, *, archive_name: str = ARCHIVE_NAME,
               max_depth: int = _MAX_DEPTH) -> tuple[list[Path], list[Path]]:
    """``(archives, trees)`` below ``search_root``.

    An archive is a regular file named ``archive_name``. A tree is a directory
    with at least one MVTec AD category folder that has a ``train`` folder.
    The search does not descend into a tree it found, into hidden directories,
    through symlinks, or deeper than ``max_depth`` levels.
    """
    root = Path(search_root)
    archives: list[Path] = []
    trees: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        if archive_name in filenames and (here / archive_name).is_file():
            archives.append(here / archive_name)
        if _is_mvtec_tree(here):
            trees.append(here)
            dirnames[:] = []
            continue
        depth = len(here.relative_to(root).parts)
        dirnames[:] = [] if depth >= max_depth else sorted(d for d in dirnames if not d.startswith("."))
    return sorted(archives), sorted(trees)


def _listing(root: Path, limit: int = 20) -> list[str]:
    """Up to ``limit`` paths two levels below ``root``, for error messages."""
    out = []
    for p in sorted(root.glob("*")) + sorted(root.glob("*/*")):
        out.append(p.relative_to(root).as_posix() + ("/" if p.is_dir() else ""))
        if len(out) >= limit:
            break
    return out


# ------------------------------------------------------------- measuring

def archive_footprint(archive: Path) -> dict[str, int]:
    """Measure what ``archive`` unpacks to by reading it to the end.

    Returns the number of files and directories, the total bytes of the files,
    and ``required_bytes``: each file rounded up to whole 4 KiB blocks plus one
    block per directory. Reading to the end of the compressed stream also
    proves the archive is complete: a truncated or corrupt one raises
    :class:`StageError` here, before anything is written.
    """
    files = dirs = member_bytes = required = 0
    try:
        with tarfile.open(archive, "r:*") as tar:
            for member in tar:
                if member.isfile():
                    files += 1
                    member_bytes += member.size
                    required += -(-member.size // _BLOCK) * _BLOCK
                elif member.isdir():
                    dirs += 1
                    required += _BLOCK
            # The tar end marker can come before the end of the compressed
            # stream; drain it so a cut in the stream's tail is caught too.
            while tar.fileobj.read(1 << 20):
                pass
    except (tarfile.TarError, EOFError, lzma.LZMAError, OSError) as exc:
        raise StageError(f"{archive} could not be read to the end ({type(exc).__name__}: {exc}); "
                         "it is truncated or corrupt") from exc
    if files == 0:
        raise StageError(f"{archive} holds no files")
    return {"files": files, "dirs": dirs, "member_bytes": member_bytes, "required_bytes": required}


def _existing_ancestor(path: Path) -> Path:
    path = Path(path).absolute()
    while not path.exists():
        path = path.parent
    return path


def check_free_space(path: Path, required_bytes: int, *,
                     disk_usage: DiskUsage = shutil.disk_usage) -> dict[str, Any]:
    """Raise :class:`StageError` unless the filesystem holding ``path`` has
    ``required_bytes`` free; otherwise return what was measured."""
    where = _existing_ancestor(Path(path))
    free = int(disk_usage(where).free)
    result = {"checked_at": str(where), "free_bytes": free, "required_bytes": int(required_bytes)}
    if free < required_bytes:
        raise StageError(
            f"not enough free disk at {where}: {required_bytes / _GB:.2f} GB needed "
            f"({required_bytes} bytes: the unpacked archive plus {HEADROOM_BYTES >> 20} MiB headroom), "
            f"{free / _GB:.2f} GB free. Nothing was extracted. Free some space or use a "
            "--data-root on a larger disk.", {"disk": result})
    return result


# ------------------------------------------------------------- notebook 01

def save_archive(archive: Path, out_dir: Path, *, integrity_report: Path,
                 expected_md5: str = MVTEC_AD_ARCHIVE_MD5,
                 expected_bytes: int = MVTEC_AD_ARCHIVE_BYTES) -> dict[str, Any]:
    """Move ``archive`` into ``out_dir``, the notebook's saved output.

    It runs only if ``integrity_report`` (written by
    ``scripts/check_datasets.py``) passed and covers all 15 MVTec AD
    categories. The archive is moved to ``<name>.part``, checked there by size
    and MD5, and renamed only if the check passes. An existing file is never
    overwritten.
    """
    archive, out_dir = Path(archive), Path(out_dir)
    try:
        data = json.loads(Path(integrity_report).read_text())
    except (OSError, ValueError) as exc:
        raise StageError(f"cannot read the integrity report {integrity_report}: {exc}") from exc
    mvtec = [r for r in data.get("reports", []) if r.get("dataset") == "mvtec_ad"]
    if data.get("ok") is not True or len(mvtec) != 1 or mvtec[0].get("ok") is not True:
        raise StageError(f"the integrity report {integrity_report} did not pass; the archive is not saved")
    covered = {c["name"].split("/")[0] for c in mvtec[0].get("counts", [])}
    if covered != set(MVTEC_CATEGORIES):
        raise StageError(f"the integrity report covers {sorted(covered)}, not all 15 categories; "
                         "the archive is not saved")
    if not archive.is_file():
        raise StageError(f"archive not found: {archive}")
    dest = out_dir / archive.name
    if dest.exists():
        raise StageError(f"{dest} exists; it is never overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        shutil.move(archive, part)
        check = verify_mvtec_archive(part, expected_md5=expected_md5, expected_bytes=expected_bytes)
        if not check.ok:
            raise StageError(f"the archive failed its check after the move: {check.problems}")
        part.replace(dest)
    finally:
        if part.exists():
            part.unlink()
    return {"archive": str(dest), "moved_from": str(archive), "integrity_report": str(integrity_report),
            "check": {**check.to_dict(), "root": str(dest)}, "saved_utc": utc_now_iso()}


# ------------------------------------------------------------- notebook 02

def stage_mvtec(
    search_root: Path,
    data_root: Path,
    *,
    subdir: str = "mvtec_anomaly_detection",
    expected_md5: str = MVTEC_AD_ARCHIVE_MD5,
    expected_bytes: int = MVTEC_AD_ARCHIVE_BYTES,
    headroom_bytes: int = HEADROOM_BYTES,
    expected: Mapping[str, MVTecCounts] = MVTEC_EXPECTED,
    categories: Iterable[str] | None = None,
    inspect_images: bool = True,
    disk_usage: DiskUsage = shutil.disk_usage,
) -> dict[str, Any]:
    """Put a verified MVTec AD tree at ``data_root / subdir``; return a report.

    The dataset is looked for below ``search_root``:

    - **An archive** (preferred, even when an extracted tree is also present):
      its size and MD5 must match the recorded values. It is then read to the
      end to measure what it unpacks to, and free space for that plus
      ``headroom_bytes`` is checked before it is extracted.
    - **No archive, one extracted tree** (Kaggle unpacked it): the tree is
      symlinked to ``data_root / subdir``; nothing is copied. No MD5 can be
      checked, and the report says so.

    Either way the full integrity check runs on the result: every count, and
    with ``inspect_images`` every image header. More than one archive, more
    than one tree without an archive, or neither, is an error. ``expected``
    and ``categories`` exist for tests on a synthetic dataset; the defaults are
    the documented counts and all 15 categories.
    """
    search_root, data_root = Path(search_root), Path(data_root)
    target = data_root / subdir
    report: dict[str, Any] = {"ok": False, "search_root": str(search_root), "data_root": str(data_root),
                              "dataset": str(target), "started_utc": utc_now_iso()}
    if not search_root.is_dir():
        raise StageError(f"{search_root} is not a directory; attach the MVTec dataset and set the "
                         "search path", report)
    if target.is_symlink() or (target.exists() and any(target.iterdir())):
        raise StageError(f"{target} exists and is not empty; it is never overwritten", report)

    archives, trees = find_mvtec(search_root)
    report["found"] = {"archives": [str(p) for p in archives], "trees": [str(p) for p in trees]}
    if len(archives) > 1:
        raise StageError(f"{len(archives)} copies of {ARCHIVE_NAME} under {search_root}: "
                         f"{report['found']['archives']}. Narrow the search path to one dataset.", report)
    if not archives and len(trees) > 1:
        raise StageError(f"no archive and {len(trees)} extracted MVTec AD trees under {search_root}: "
                         f"{report['found']['trees']}. Narrow the search path to one dataset.", report)
    if not archives and not trees:
        raise StageError(f"neither {ARCHIVE_NAME} nor an extracted MVTec AD tree found under "
                         f"{search_root} (searched {_MAX_DEPTH} levels). Its contents begin: "
                         f"{_listing(search_root)}", report)

    if archives:
        archive = archives[0]
        report["source"] = "archive"
        report["source_path"] = str(archive)
        if trees:
            report["ignored_trees"] = report["found"]["trees"]
        check = verify_mvtec_archive(archive, expected_md5=expected_md5, expected_bytes=expected_bytes)
        report["archive_check"] = check.to_dict()
        if not check.ok:
            raise StageError(f"{archive} failed its check against docs/datasets.md §1.6: {check.problems}",
                             report)
        try:
            footprint = archive_footprint(archive)
        except StageError as exc:
            raise StageError(str(exc), report) from exc
        report["footprint"] = footprint
        try:
            report["disk"] = check_free_space(data_root, footprint["required_bytes"] + headroom_bytes,
                                              disk_usage=disk_usage)
        except StageError as exc:
            report.update(exc.report)
            raise StageError(str(exc), report) from exc
        try:
            extract_dataset(archive, data_root, subdir)
        except (FetchError, tarfile.TarError, EOFError, lzma.LZMAError, OSError) as exc:
            raise StageError(f"extracting {archive} failed ({type(exc).__name__}: {exc}); "
                             "the partial tree was removed", report) from exc
    else:
        tree = trees[0]
        report["source"] = "extracted_tree"
        report["source_path"] = str(tree)
        report["note"] = ("No archive was found, so Kaggle has probably unpacked it. The tree is "
                          "linked, not copied. It is checked by counts and image headers only: "
                          "it has no MD5 to compare.")
        data_root.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.rmdir()                               # empty, checked above
        target.symlink_to(tree.absolute(), target_is_directory=True)

    integrity = check_mvtec(target, expected=expected, categories=categories, inspect_images=inspect_images)
    report["integrity"] = integrity.to_dict()
    report["integrity_inspected_images"] = inspect_images
    if not integrity.ok:
        raise StageError(f"the staged dataset failed its integrity check:\n{integrity.summary()}", report)
    report.update(ok=True, finished_utc=utc_now_iso())
    return report
