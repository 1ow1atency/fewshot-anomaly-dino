"""Support for the Kaggle notebooks, kept here so the notebooks hold no logic.

- :func:`check_clone`: the checkout is exactly a git tag (detached HEAD at the
  tag's commit) and the tree is clean, so every result names reproducible code.
- :func:`install_plan`: which requirements are missing or out of range. The
  preinstalled GPU stack (:data:`PROTECTED`) is never installed or upgraded;
  if it does not satisfy ``requirements.txt`` the plan says so and the notebook
  stops, rather than letting pip replace Kaggle's CUDA build of torch.
- :func:`environment_report`: the versions actually in use (including pillow
  and torch's CUDA build) and the GPU, saved beside the results.
- :func:`restore_outputs`: copy a previous session's sweep outputs and
  manifests back into a fresh clone, so a sweep cut off by the session limit
  resumes. Existing files are never overwritten; a differing file stops it.
- :func:`restore_from`: the same, from whatever a previous session saved:
  - its ``<sweep>_outputs.tar.gz``, verified against its manifest (issue #13);
  - that archive unpacked by Kaggle, also verified;
  - or, for output saved by notebook 02 before issue #13, the saved clone's
    folder, which has no manifest and cannot be verified.
"""

from __future__ import annotations

import filecmp
import importlib.metadata
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fsad.utils.outputs_archive import (
    ARCHIVE_SUFFIX,
    MANIFEST_NAME,
    OutputsArchiveError,
    temporary_unpack,
    verify_outputs_tree,
)
from fsad.utils.provenance import git_commit, git_is_dirty, repo_root, utc_now_iso

__all__ = [
    "PROTECTED",
    "ReqStatus",
    "check_clone",
    "environment_report",
    "install_plan",
    "requirement_status",
    "restore_from",
    "restore_outputs",
]

#: Preinstalled on Kaggle and Colab with matching CUDA builds (constraints-kaggle.txt).
PROTECTED: frozenset[str] = frozenset({"torch", "torchvision", "numpy", "scipy", "scikit-learn"})

#: Reported in the environment record, beyond what requirements.txt lists.
_REPORTED = ("torch", "torchvision", "numpy", "scipy", "scikit-learn", "pillow",
             "opencv-python-headless", "pyyaml", "mlflow", "tqdm", "matplotlib", "packaging")


def _git(*args: str, cwd: Path) -> str | None:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def check_clone(tag: str, cwd: Path | None = None) -> str:
    """Return the commit if HEAD is detached exactly at ``tag`` and the tree is
    clean; raise ``RuntimeError`` otherwise."""
    root = cwd or repo_root()
    head = _git("rev-parse", "HEAD", cwd=root)
    tagged = _git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}", cwd=root)
    if tagged is None:
        raise RuntimeError(f"no tag {tag!r} in this clone; clone with --branch <tag>")
    if head != tagged:
        raise RuntimeError(f"HEAD {head} is not tag {tag!r} ({tagged})")
    if _git("symbolic-ref", "-q", "HEAD", cwd=root) is not None:
        raise RuntimeError("HEAD is on a branch; check out the tag itself (detached HEAD)")
    if git_is_dirty(cwd=root) is not False:
        raise RuntimeError("the clone is not clean; results from it could not back a reported number")
    return head


@dataclass(frozen=True)
class ReqStatus:
    name: str
    spec: str
    installed: str | None

    @property
    def satisfied(self) -> bool:
        from packaging.specifiers import SpecifierSet

        return self.installed is not None and SpecifierSet(self.spec).contains(
            self.installed, prereleases=True)

    @property
    def requirement(self) -> str:
        return f"{self.name}{self.spec}"


def requirement_status(requirements: Path) -> list[ReqStatus]:
    """Each requirement of the file with the installed version, if any."""
    from packaging.requirements import Requirement

    out = []
    for line in Path(requirements).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        req = Requirement(line)
        try:
            installed = importlib.metadata.version(req.name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        out.append(ReqStatus(req.name.lower(), str(req.specifier), installed))
    return out


def install_plan(statuses: list[ReqStatus]) -> tuple[list[str], list[str]]:
    """``(to_install, problems)``: unsatisfied unprotected requirements, and
    unsatisfied protected ones, which are reported, never installed."""
    to_install, problems = [], []
    for s in statuses:
        if s.satisfied:
            continue
        if s.name in PROTECTED:
            problems.append(f"{s.name} {s.installed or 'missing'} does not satisfy {s.spec}; "
                            "not replacing the preinstalled build")
        else:
            to_install.append(s.requirement)
    return to_install, problems


def protected_constraints(statuses: list[ReqStatus]) -> list[str]:
    """``name==installed`` for the protected packages, as a pip constraints
    list, so installing anything else cannot move them."""
    return [f"{s.name}=={s.installed}" for s in statuses if s.name in PROTECTED and s.installed]


def _version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_report(tag: str | None = None) -> dict[str, Any]:
    import torch

    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append({"index": i, "name": p.name, "memory_gb": round(p.total_memory / 1e9, 2),
                         "capability": f"{p.major}.{p.minor}"})
    try:
        import cv2
        cv2_version = cv2.__version__
    except ImportError:
        cv2_version = None
    try:
        from PIL import Image
        pil_version = Image.__version__
    except ImportError:
        pil_version = None
    return {
        "created_utc": utc_now_iso(), "git_commit": git_commit(), "git_tag": tag,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": {d: _version(d) for d in _REPORTED},
        "PIL.__version__": pil_version, "cv2.__version__": cv2_version,
        "torch": {"version": torch.__version__, "cuda_build": torch.version.cuda,
                  "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
                  "cuda_available": torch.cuda.is_available()},
        "gpus": gpus,
    }


def restore_outputs(source: Path, dest: Path | None = None) -> dict[str, int]:
    """Copy ``source/results/{sweeps,manifests}`` into ``dest/results``.

    Identical files are left alone; new files are copied; a file that exists
    with different contents stops the restore before anything is copied.
    """
    dest = dest or repo_root()
    pairs = []
    for sub in ("sweeps", "manifests"):
        base = Path(source) / "results" / sub
        if base.is_dir():
            for f in sorted(p for p in base.rglob("*") if p.is_file()):
                pairs.append((f, Path(dest) / "results" / sub / f.relative_to(base)))
    if not pairs:
        raise RuntimeError(f"no results/sweeps or results/manifests under {source}")
    conflicts = [str(d) for s, d in pairs if d.exists() and not filecmp.cmp(s, d, shallow=False)]
    if conflicts:
        raise RuntimeError(f"{len(conflicts)} file(s) differ from the ones to restore, e.g. "
                           f"{conflicts[0]}; nothing was copied")
    copied = same = 0
    for s, d in pairs:
        if d.exists():
            same += 1
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
        copied += 1
    return {"copied": copied, "identical": same}


def _restore_archive(archive: Path, dest: Path | None) -> dict[str, Any]:
    tmp, manifest = temporary_unpack(archive)
    try:
        counts = ({"copied": 0, "identical": 0} if manifest["n_files"] == 0
                  else restore_outputs(Path(tmp.name), dest))
    finally:
        tmp.cleanup()
    return {**counts, "source": str(archive), "kind": "archive", "verified": True,
            "packed_utc": manifest["created_utc"], "reason": manifest["reason"]}


def restore_from(source: Path | str, dest: Path | None = None) -> dict[str, Any]:
    """Restore a previous session's outputs from ``source``.

    ``source`` may be any of these:

    - an outputs archive;
    - a folder holding exactly one ``*_outputs.tar.gz``;
    - a folder holding an unpacked archive (``outputs_manifest.json`` plus
      ``results/``);
    - a saved clone from before issue #13 (``results/`` without a manifest,
      restored as before but unverified).

    Every form goes through :func:`restore_outputs`, so nothing is
    overwritten and a differing file stops the restore.
    """
    source = Path(source)
    if source.is_file():
        return _restore_archive(source, dest)
    if not source.is_dir():
        raise RuntimeError(f"{source} does not exist")
    if (source / MANIFEST_NAME).is_file():
        manifest = verify_outputs_tree(source)
        counts = ({"copied": 0, "identical": 0} if manifest["n_files"] == 0
                  else restore_outputs(source, dest))
        return {**counts, "source": str(source), "kind": "unpacked archive", "verified": True,
                "packed_utc": manifest["created_utc"], "reason": manifest["reason"]}
    if (source / "results").is_dir():
        return {**restore_outputs(source, dest), "source": str(source),
                "kind": "saved clone without a manifest (notebook 02 before issue #13)", "verified": False}
    archives = sorted(p for p in source.iterdir() if p.name.endswith(ARCHIVE_SUFFIX) and p.is_file())
    if len(archives) == 1:
        return _restore_archive(archives[0], dest)
    if archives:
        raise RuntimeError(f"{len(archives)} outputs archives in {source}: "
                           f"{[p.name for p in archives]}; give the file itself")
    raise RuntimeError(f"no outputs archive, unpacked archive or results/ folder in {source}; it holds "
                       f"{sorted(p.name for p in source.iterdir())[:20]}")

