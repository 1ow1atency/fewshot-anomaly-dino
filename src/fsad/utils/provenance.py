"""Provenance: what produced a file, so a number can be traced back to it.

Rule 1 of ``CLAUDE.md`` requires every results file to record the config, the
seed and the git commit of the working tree. This module supplies the last of
those, plus the hashing and repository-location helpers the other two need.

Nothing here writes to git. It only reads: ``git rev-parse`` and
``git status``.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

__all__ = [
    "CODE_PATHS",
    "code_fingerprint",
    "DIRTY_CHECK_EXCLUDES",
    "DirtyTreeError",
    "GIT_COMMIT_ENV",
    "ProvenanceError",
    "git_commit",
    "git_is_dirty",
    "repo_root",
    "run_provenance",
    "sha256_file",
    "sha256_text",
    "stable_int",
    "utc_now_iso",
]

#: Fallback for environments that have the code but no ``.git`` directory, such
#: as a Kaggle notebook where the repository was attached as a dataset rather
#: than cloned. Set it to the commit the code was taken from.
GIT_COMMIT_ENV = "FSAD_GIT_COMMIT"


#: Paths a run writes into the repository itself, and which are therefore not
#: evidence that the *code* differs from the commit. Support manifests (ADR-012),
#: sweep outputs and reports (ADR-015) are committed, so git does not ignore
#: them; without this exclusion the first file a run wrote would mark the tree
#: dirty and every later run would be refused.
DIRTY_CHECK_EXCLUDES: tuple[str, ...] = ("results/manifests", "results/sweeps", "results/reports")


class ProvenanceError(RuntimeError):
    """Raised when provenance that must be recorded cannot be determined."""


class DirtyTreeError(ProvenanceError):
    """The working tree is not provably clean and the run is not exploratory.

    ADR-012: output from a dirty tree may never back a reported result, because
    the code that ran is not the code at the recorded commit.
    """


def repo_root(start: Path | None = None) -> Path:
    """The repository root: the nearest ancestor containing ``pyproject.toml``.

    Configs and the committed category split live at fixed paths relative to
    it. Searching upward from this file works for the editable install the
    README prescribes.
    """
    here = (start or Path(__file__)).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise ProvenanceError(
        f"could not find the repository root (no pyproject.toml above {here}). "
        "Install the package in editable mode with `pip install -e .` from a "
        "clone of the repository."
    )


def _run_git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip()


def git_commit(cwd: Path | None = None) -> str:
    """The full commit hash of ``HEAD``.

    Falls back to the ``FSAD_GIT_COMMIT`` environment variable when git is
    unavailable. If neither yields a commit, raises rather than returning a
    placeholder: a manifest or results file without a commit hash is exactly
    what rule 1 forbids, and a fake value would be worse than none.
    """
    root = cwd or repo_root()
    commit = _run_git(["rev-parse", "HEAD"], root)
    if commit:
        return commit
    env = os.environ.get(GIT_COMMIT_ENV, "").strip()
    if env:
        return env
    raise ProvenanceError(
        "cannot determine the git commit: git is unavailable or this is not a "
        f"repository, and {GIT_COMMIT_ENV} is not set. Results must record the "
        f"commit that produced them (CLAUDE.md rule 1). Set {GIT_COMMIT_ENV} to "
        "the commit the code was taken from."
    )


def git_is_dirty(cwd: Path | None = None) -> bool | None:
    """Whether the working tree has uncommitted changes; ``None`` if unknown.

    Recorded beside the commit hash because a hash from a dirty tree does not
    reproduce the run: the code that ran is not the code at that commit.
    Untracked files count as changes. Paths in :data:`DIRTY_CHECK_EXCLUDES`,
    which runs write themselves, do not.
    """
    try:
        root = cwd or repo_root()
    except ProvenanceError:
        return None
    excludes = [f":(exclude){p}" for p in DIRTY_CHECK_EXCLUDES]
    status = _run_git(["status", "--porcelain", "--", ".", *excludes], root)
    if status is None:
        return None
    return bool(status)


def run_provenance(*, exploratory: bool, cwd: Path | None = None) -> dict[str, object]:
    """The provenance fields every manifest and results file records.

    Returns ``{"git_commit", "git_dirty", "exploratory"}``. ADR-012: unless the
    caller declares the run exploratory, the working tree must be **provably**
    clean -- ``git_dirty is False``. A dirty tree raises, and so does an unknown
    state (``None``, e.g. code attached without ``.git`` and identified only by
    ``FSAD_GIT_COMMIT``), because cleanliness that cannot be checked cannot back
    a reported result either.

    Raising here, before any compute is spent, is deliberate: a long run whose
    output would later be refused by the reporting code is better stopped at the
    start.
    """
    commit = git_commit(cwd)
    dirty = git_is_dirty(cwd)
    if dirty is not False and not exploratory:
        state = "has uncommitted changes" if dirty else "cannot be checked for uncommitted changes"
        raise DirtyTreeError(
            f"the working tree {state}, so commit {commit[:12]} does not identify "
            "the code that would run. Output from such a run may never back a "
            "reported result (ADR-012). Commit your changes, or pass "
            "exploratory=True for debug work; the output is then labelled "
            "exploratory and the reporting code refuses it by default."
        )
    return {"git_commit": commit, "git_dirty": dirty, "exploratory": bool(exploratory)}


#: What a run's numbers can depend on. Two commits with the same objects here
#: run the same code on the same configs, whatever else (docs, results, sweep
#: files) differs between them. Used to tie the sanity check's stage B to the
#: code that passed stage A (docs/sanity_check.md).
CODE_PATHS: tuple[str, ...] = ("src", "scripts", "configs", "pyproject.toml", "requirements.txt")


def code_fingerprint(commit: str = "HEAD", cwd: Path | None = None) -> dict[str, str | None]:
    """The git object id of each of :data:`CODE_PATHS` at ``commit``.

    Works in a shallow clone (only ``commit``'s own tree is read). A path absent
    at ``commit`` maps to ``None``. Raises :class:`ProvenanceError` if git
    cannot resolve ``commit`` at all: a fingerprint that cannot be computed
    must not compare equal to anything.
    """
    root = cwd or repo_root()
    if _run_git(["rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"], root) is None:
        raise ProvenanceError(f"cannot resolve commit {commit!r} with git in {root}")
    return {path: _run_git(["rev-parse", "--verify", "--quiet", f"{commit}:{path}"], root)
            for path in CODE_PATHS}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file's bytes, read in chunks to bound memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_int(text: str) -> int:
    """A 64-bit integer derived from ``text``, identical on every run.

    Python's built-in ``hash`` is salted per process (``PYTHONHASHSEED``), so it
    cannot be used to derive seeds that must reproduce across sessions.
    """
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
