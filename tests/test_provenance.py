"""Git commit and hashing helpers that every manifest and results file uses."""

from __future__ import annotations

import hashlib
import re

import pytest

from fsad.utils.provenance import (
    GIT_COMMIT_ENV,
    ProvenanceError,
    git_commit,
    git_is_dirty,
    repo_root,
    sha256_file,
    stable_int,
)


def test_repo_root_holds_pyproject():
    assert (repo_root() / "pyproject.toml").is_file()


def test_git_commit_is_a_full_hash():
    assert re.fullmatch(r"[0-9a-f]{40}", git_commit())


def test_env_fallback_outside_a_repository(tmp_path, monkeypatch):
    monkeypatch.setenv(GIT_COMMIT_ENV, "a" * 40)
    assert git_commit(cwd=tmp_path) == "a" * 40


def test_no_commit_raises_rather_than_inventing_one(tmp_path, monkeypatch):
    monkeypatch.delenv(GIT_COMMIT_ENV, raising=False)
    with pytest.raises(ProvenanceError, match=GIT_COMMIT_ENV):
        git_commit(cwd=tmp_path)


def test_dirty_state_unknown_outside_a_repository(tmp_path):
    assert git_is_dirty(cwd=tmp_path) is None
    assert isinstance(git_is_dirty(), bool)


def test_stable_int_is_fixed_and_not_pythons_salted_hash():
    expected = int.from_bytes(hashlib.sha256(b"bottle").digest()[:8], "big")
    assert stable_int("bottle") == expected
    assert 0 <= stable_int("bottle") < 2**64


def test_sha256_file(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"x" * 3_000_000)
    assert sha256_file(p, chunk_size=4096) == hashlib.sha256(b"x" * 3_000_000).hexdigest()
