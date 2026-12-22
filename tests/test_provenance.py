"""Git commit and hashing helpers that every manifest and results file uses."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess

import pytest

from fsad.utils.provenance import (
    GIT_COMMIT_ENV,
    DirtyTreeError,
    ProvenanceError,
    git_commit,
    git_is_dirty,
    repo_root,
    run_provenance,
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


# ------------------------------------------------- dirty trees (ADR-012)

def _git(repo, *args):
    # Identity passed per command, so no git config is changed anywhere.
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
                   cwd=repo, check=True, capture_output=True)


@pytest.fixture
def clean_repo(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not available")
    (tmp_path / ".gitignore").write_text("results/*\n!results/README.md\n!results/manifests/\n")
    (tmp_path / "code.py").write_text("x = 1\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def test_clean_checkout_is_clean(clean_repo):
    assert git_is_dirty(cwd=clean_repo) is False


def test_writing_manifests_does_not_dirty_the_tree(clean_repo):
    """Manifests are tracked, so without the exclusion the first one a run
    wrote would make every later draw in that run look dirty, and be refused."""
    m = clean_repo / "results" / "manifests" / "mvtec_ad" / "bottle"
    m.mkdir(parents=True)
    (m / "k1_random_seed1000.json").write_text("{}")
    assert git_is_dirty(cwd=clean_repo) is False


@pytest.mark.parametrize("rel", ["results/sweeps/s/results/mvtec_ad/bottle/default/k1_seed0.json",
                                 "results/sweeps/s/progress.jsonl", "results/reports/s.md"])
def test_writing_sweep_outputs_does_not_dirty_the_tree(clean_repo, rel):
    """ADR-015: sweep outputs and reports are committed, and a sweep writes them
    as it goes; they must not make the next run of the same sweep look dirty."""
    (clean_repo / ".gitignore").write_text(
        "results/*\n!results/README.md\n!results/manifests/\n!results/sweeps/\n!results/reports/\n")
    _git(clean_repo, "commit", "-qam", "ignore rules")
    path = clean_repo / rel
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    assert git_is_dirty(cwd=clean_repo) is False


@pytest.mark.parametrize("change", ["edit", "untracked"])
def test_code_changes_make_the_tree_dirty(clean_repo, change):
    if change == "edit":
        (clean_repo / "code.py").write_text("x = 2\n")
    else:
        (clean_repo / "helper.py").write_text("y = 1\n")
    assert git_is_dirty(cwd=clean_repo) is True


def test_run_provenance_clean(clean_repo):
    p = run_provenance(exploratory=False, cwd=clean_repo)
    assert p["git_dirty"] is False and p["exploratory"] is False
    assert re.fullmatch(r"[0-9a-f]{40}", p["git_commit"])


def test_run_provenance_dirty_requires_exploratory(clean_repo):
    (clean_repo / "code.py").write_text("x = 2\n")
    with pytest.raises(DirtyTreeError, match="uncommitted changes"):
        run_provenance(exploratory=False, cwd=clean_repo)
    p = run_provenance(exploratory=True, cwd=clean_repo)
    assert p["git_dirty"] is True and p["exploratory"] is True


def test_run_provenance_unknown_state_requires_exploratory(tmp_path, monkeypatch):
    """No .git, commit known only from FSAD_GIT_COMMIT: cleanliness cannot be
    checked, so the run cannot back a reported result."""
    monkeypatch.setenv(GIT_COMMIT_ENV, "b" * 40)
    with pytest.raises(DirtyTreeError, match="cannot be checked"):
        run_provenance(exploratory=False, cwd=tmp_path)
    assert run_provenance(exploratory=True, cwd=tmp_path)["git_dirty"] is None


def test_code_fingerprint_names_code_objects_and_works_shallow(tmp_path):
    """Stage B of the sanity check compares this fingerprint with stage A's; on
    Kaggle the clone is shallow, so only the commit's own tree may be needed."""
    from fsad.utils.provenance import CODE_PATHS, code_fingerprint

    if shutil.which("git") is None:
        pytest.skip("git not available")
    src = tmp_path / "src_repo"
    (src / "src").mkdir(parents=True)
    (src / "src" / "a.py").write_text("x = 1\n")
    (src / "docs.md").write_text("notes\n")
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    subprocess.run(["git", "init", "-q"], cwd=src, check=True)
    subprocess.run([*git, "add", "."], cwd=src, check=True)
    subprocess.run([*git, "commit", "-qm", "one"], cwd=src, check=True)
    first = code_fingerprint("HEAD", cwd=src)
    assert set(first) == set(CODE_PATHS) and first["src"] and first["scripts"] is None
    (src / "docs.md").write_text("more notes\n")                  # not code: same fingerprint
    subprocess.run([*git, "commit", "-qam", "docs"], cwd=src, check=True)
    assert code_fingerprint("HEAD", cwd=src) == first
    (src / "src" / "a.py").write_text("x = 2\n")
    subprocess.run([*git, "commit", "-qam", "code"], cwd=src, check=True)
    assert code_fingerprint("HEAD", cwd=src)["src"] != first["src"]
    shallow = tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{src}", str(shallow)], check=True)
    assert code_fingerprint("HEAD", cwd=shallow) == code_fingerprint("HEAD", cwd=src)
    with pytest.raises(ProvenanceError):
        code_fingerprint("0" * 40, cwd=src)
