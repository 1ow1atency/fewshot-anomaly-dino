"""One verified archive of a sweep's outputs, so a Kaggle session saves one file.

Kaggle keeps at most 500 files of a notebook's saved output and drops the rest
without an error (ADR-016). A sweep writes a config and a results file per run,
plus support manifests and logs, so it can pass that limit. Notebook 02
therefore keeps its clone in ``/tmp`` and saves only
``<sweep>_outputs.tar.gz``, built here.

**What is packed:** every regular, non-hidden file under
``results/sweeps/<name>/`` and ``results/manifests/``, with paths relative to
the repository root. That covers:

- ``sweep.json``, the generated configs and the per-run results;
- ``progress.jsonl``;
- the environment and data-staging records;
- the support manifests.

Hidden files, such as the ``.tmp`` files of an atomic write in progress, are
left out.

**The manifest.** The archive's first member, ``outputs_manifest.json``, lists
every other member with its size and SHA-256. Each file is read once, and the
same bytes are hashed and archived, so a file that grows while a sweep runs
(``progress.jsonl``) is still described exactly.

**Writing and reading.** The archive is written to ``<name>.part``, read back
and verified against its manifest, and only then renamed into place. A reader
(:func:`read_outputs_archive`) accepts an archive only if all of these hold:

- the gzip stream reads to its end;
- the manifest comes first;
- every member is a regular file under one of the two directories;
- no file is missing, extra, duplicated or changed.

A truncated or altered archive is refused.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
import tempfile
import time
import zlib
from pathlib import Path, PurePosixPath
from typing import Any

from fsad.utils.provenance import utc_now_iso

__all__ = [
    "ARCHIVE_SUFFIX",
    "MANIFEST_NAME",
    "OutputsArchiveError",
    "archive_name",
    "pack_outputs",
    "read_outputs_archive",
    "verify_outputs_tree",
]

MANIFEST_NAME = "outputs_manifest.json"
ARCHIVE_SUFFIX = "_outputs.tar.gz"
FORMAT = "fsad-sweep-outputs"
FORMAT_VERSION = 1
_ALLOWED = ("results/sweeps/", "results/manifests/")


class OutputsArchiveError(RuntimeError):
    """An outputs archive (or unpacked tree) is missing, truncated or altered."""


def archive_name(sweep_name: str) -> str:
    return f"{sweep_name}{ARCHIVE_SUFFIX}"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_path(name: str) -> None:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not name.startswith(_ALLOWED) or name != p.as_posix():
        raise OutputsArchiveError(f"member {name!r} is not a relative path under "
                                  f"{' or '.join(_ALLOWED)}")


def _snapshot(repo: Path, sweep_dir: Path) -> list[tuple[str, bytes]]:
    """``(relative path, bytes)`` of every file to pack, sorted, each read once."""
    repo = Path(repo).resolve()
    sweep_dir = Path(sweep_dir).resolve()
    try:
        rel = sweep_dir.relative_to(repo).as_posix() + "/"
    except ValueError:
        raise OutputsArchiveError(f"{sweep_dir} is not inside the repository {repo}") from None
    if not rel.startswith("results/sweeps/") or rel.count("/") != 3:
        raise OutputsArchiveError(f"{rel} is not a sweep directory results/sweeps/<name>/")
    out = []
    for base in (sweep_dir, repo / "results" / "manifests"):
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            parts = path.relative_to(repo).parts
            if any(part.startswith(".") for part in parts) or path.is_symlink() or not path.is_file():
                continue
            out.append((PurePosixPath(*parts).as_posix(), path.read_bytes()))
    return out


def pack_outputs(repo: Path, sweep_dir: Path, out_dir: Path, *, sweep_name: str,
                 reason: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Write ``out_dir/<sweep_name>_outputs.tar.gz``; return its manifest.

    ``reason`` records why it was packed (``progress``, ``final``,
    ``failure``...). An existing archive of the same name is replaced only by
    a new one that has passed verification; a failed pack leaves the previous
    archive in place.
    """
    files = _snapshot(repo, sweep_dir)
    manifest = {
        "format": FORMAT, "format_version": FORMAT_VERSION, "sweep": sweep_name, "reason": reason,
        "created_utc": utc_now_iso(), **(extra or {}),
        "n_files": len(files), "total_bytes": sum(len(b) for _, b in files),
        "files": [{"path": p, "bytes": len(b), "sha256": _sha256(b)} for p, b in files],
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / archive_name(sweep_name)
    part = final.with_name(final.name + ".part")
    mtime = int(time.time())

    def add(tar: tarfile.TarFile, name: str, data: bytes) -> None:
        info = tarfile.TarInfo(name)
        info.size, info.mtime, info.mode = len(data), mtime, 0o644
        tar.addfile(info, io.BytesIO(data))

    try:
        with tarfile.open(part, "w:gz") as tar:
            add(tar, MANIFEST_NAME, (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
            for name, data in files:
                add(tar, name, data)
        written, _ = read_outputs_archive(part)
        if written != manifest:
            raise OutputsArchiveError(f"{part} does not read back as written")
        os.replace(part, final)
    finally:
        if part.exists():
            part.unlink()
    return {**manifest, "archive": str(final), "archive_bytes": final.stat().st_size}


def _compare(manifest: dict[str, Any], found: dict[str, tuple[int, str]], where: str) -> None:
    listed = {f["path"]: (f["bytes"], f["sha256"]) for f in manifest.get("files", [])}
    if len(listed) != len(manifest.get("files", [])) or manifest.get("n_files") != len(listed):
        raise OutputsArchiveError(f"{where}: the manifest's file list is inconsistent")
    missing = sorted(set(listed) - set(found))
    extra = sorted(set(found) - set(listed))
    changed = sorted(p for p in set(listed) & set(found) if listed[p] != found[p])
    if missing or extra or changed:
        parts = [f"{len(v)} {k} (e.g. {v[0]})" for k, v in
                 (("missing", missing), ("not in the manifest", extra), ("changed", changed)) if v]
        raise OutputsArchiveError(f"{where} does not match its manifest: " + "; ".join(parts))


def _check_manifest_header(manifest: Any, where: str) -> None:
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise OutputsArchiveError(f"{where}: not a {FORMAT} manifest")
    if manifest.get("format_version") != FORMAT_VERSION:
        raise OutputsArchiveError(f"{where}: manifest format version {manifest.get('format_version')}, "
                                  f"this code reads {FORMAT_VERSION}")


def read_outputs_archive(path: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    """``(manifest, {path: bytes})`` of a verified archive; raise
    :class:`OutputsArchiveError` if it is truncated, corrupt or altered."""
    path = Path(path)
    contents: dict[str, bytes] = {}
    try:
        with tarfile.open(path, "r:gz") as tar:
            first = tar.next()
            if first is None or first.name != MANIFEST_NAME or not first.isfile():
                raise OutputsArchiveError(
                    f"{path} does not start with {MANIFEST_NAME}. An archive written by the "
                    "notebook 02 before issue #13 has no manifest: unpack it and restore from "
                    "its fewshot-anomaly-dino folder instead.")
            manifest = json.loads(tar.extractfile(first).read())
            for member in tar:                       # iterates from the first member again
                if member is first:
                    continue
                if not member.isfile():
                    raise OutputsArchiveError(f"{path}: member {member.name!r} is not a regular file")
                _check_path(member.name)
                if member.name in contents:
                    raise OutputsArchiveError(f"{path}: member {member.name!r} appears twice")
                contents[member.name] = tar.extractfile(member).read()
            while tar.fileobj.read(1 << 20):        # to the end, so the gzip trailer is checked
                pass
    except OutputsArchiveError:
        raise
    except (tarfile.TarError, EOFError, zlib.error, OSError, ValueError) as exc:
        raise OutputsArchiveError(f"{path} could not be read to the end ({type(exc).__name__}: {exc}); "
                                  "it is truncated or corrupt") from exc
    _check_manifest_header(manifest, str(path))
    _compare(manifest, {p: (len(b), _sha256(b)) for p, b in contents.items()}, str(path))
    return manifest, contents


def verify_outputs_tree(root: Path) -> dict[str, Any]:
    """Verify an unpacked archive (``root`` holds ``outputs_manifest.json`` and
    ``results/``) against its manifest; return the manifest."""
    root = Path(root)
    try:
        manifest = json.loads((root / MANIFEST_NAME).read_text())
    except (OSError, ValueError) as exc:
        raise OutputsArchiveError(f"cannot read {root / MANIFEST_NAME}: {exc}") from exc
    _check_manifest_header(manifest, str(root))
    found = {}
    for sub in ("results/sweeps", "results/manifests"):
        base = root / sub
        if base.is_dir():
            for p in base.rglob("*"):
                if p.is_file():
                    data = p.read_bytes()
                    found[p.relative_to(root).as_posix()] = (len(data), _sha256(data))
    _compare(manifest, found, str(root))
    return manifest


def unpack_verified(path: Path, dest: Path) -> dict[str, Any]:
    """Read and verify ``path``, then write its files under ``dest``."""
    manifest, contents = read_outputs_archive(path)
    for name, data in contents.items():
        target = Path(dest) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return manifest


def temporary_unpack(path: Path) -> tuple[tempfile.TemporaryDirectory, dict[str, Any]]:
    """Verify and unpack into a temporary directory the caller cleans up."""
    tmp = tempfile.TemporaryDirectory(prefix="fsad-outputs-")
    try:
        return tmp, unpack_verified(path, Path(tmp.name))
    except BaseException:
        tmp.cleanup()
        raise
