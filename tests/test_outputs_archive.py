"""One verified archive of a sweep's outputs (issue #13): packing, the manifest,
refusal of truncated or altered archives, and restore from every saved form."""

from __future__ import annotations

import gzip
import io
import json
import tarfile
from pathlib import Path

import pytest

from fsad.utils.kaggle import restore_from, restore_outputs
from fsad.utils.outputs_archive import (
    MANIFEST_NAME,
    OutputsArchiveError,
    archive_name,
    pack_outputs,
    read_outputs_archive,
    verify_outputs_tree,
)

FILES = {
    "results/sweeps/s/sweep.json": "{}\n",
    "results/sweeps/s/progress.jsonl": '{"event": "sweep_start"}\n',
    "results/sweeps/s/configs/v/screw/k1_seed1000.yaml": "a: 1\n",
    "results/sweeps/s/results/mvtec_ad/screw/v/k1_seed1000.json": '{"metrics": {}}\n',
    "results/sweeps/s/environment/20270101T000000Z.json": "{}\n",
    "results/manifests/mvtec_ad/screw/k1_random_seed1000.json": '{"support": []}\n',
}


def _repo(tmp_path: Path, files=FILES) -> Path:
    repo = tmp_path / "repo"
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    return repo


def _pack(repo: Path, out: Path, reason="final"):
    return pack_outputs(repo, repo / "results" / "sweeps" / "s", out, sweep_name="s", reason=reason)


def _rewrite(src: Path, dst: Path, edit) -> None:
    """Copy an archive member by member through ``edit(name, data) -> [(name, data)]``."""
    with tarfile.open(src, "r:gz") as tin, tarfile.open(dst, "w:gz") as tout:
        for m in tin:
            for name, data in edit(m.name, tin.extractfile(m).read()):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tout.addfile(info, io.BytesIO(data))


# ------------------------------------------------------------------ packing

def test_pack_holds_every_output_and_reads_back(tmp_path):
    repo = _repo(tmp_path)
    (repo / "results/sweeps/s/results/mvtec_ad/screw/v/.x.tmp").write_text("partial")   # atomic write
    (repo / "results/sweeps/other/r.json").parent.mkdir(parents=True)
    (repo / "results/sweeps/other/r.json").write_text("{}")                             # another sweep
    (repo / "results/features").symlink_to(tmp_path, target_is_directory=True)          # the cache link
    m = _pack(repo, tmp_path / "out")
    assert Path(m["archive"]).name == archive_name("s") == "s_outputs.tar.gz"
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["s_outputs.tar.gz"]       # one file
    manifest, contents = read_outputs_archive(Path(m["archive"]))
    assert sorted(contents) == sorted(FILES) and manifest["n_files"] == len(FILES)
    assert {p: b.decode() for p, b in contents.items()} == FILES
    assert manifest["reason"] == "final" and manifest["sweep"] == "s"


def test_manifest_is_the_first_member(tmp_path):
    m = _pack(_repo(tmp_path), tmp_path / "out")
    with tarfile.open(m["archive"]) as tar:
        assert tar.next().name == MANIFEST_NAME


def test_repacking_replaces_the_archive(tmp_path):
    repo = _repo(tmp_path)
    _pack(repo, tmp_path / "out", reason="progress")
    (repo / "results/sweeps/s/results/mvtec_ad/screw/v/k2_seed1000.json").write_text("{}")
    m = _pack(repo, tmp_path / "out")
    assert m["n_files"] == len(FILES) + 1 and read_outputs_archive(Path(m["archive"]))[0]["reason"] == "final"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["s_outputs.tar.gz"]


def test_a_failed_pack_keeps_the_previous_archive(tmp_path, monkeypatch):
    import fsad.utils.outputs_archive as oa

    repo = _repo(tmp_path)
    first = Path(_pack(repo, tmp_path / "out")["archive"]).read_bytes()

    def broken(path):
        raise OutputsArchiveError("simulated")

    monkeypatch.setattr(oa, "read_outputs_archive", broken)
    with pytest.raises(OutputsArchiveError, match="simulated"):
        _pack(repo, tmp_path / "out")
    assert (tmp_path / "out" / "s_outputs.tar.gz").read_bytes() == first
    assert not list((tmp_path / "out").glob("*.part"))


def test_empty_outputs_still_pack(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    m = pack_outputs(repo, repo / "results" / "sweeps" / "s", tmp_path / "out", sweep_name="s", reason="failure")
    assert m["n_files"] == 0
    assert restore_from(Path(m["archive"]), tmp_path / "dest")["copied"] == 0


def test_only_a_sweep_directory_can_be_packed(tmp_path):
    repo = _repo(tmp_path)
    with pytest.raises(OutputsArchiveError, match="not a sweep directory"):
        pack_outputs(repo, repo / "results", tmp_path / "out", sweep_name="s", reason="x")
    with pytest.raises(OutputsArchiveError, match="not inside"):
        pack_outputs(repo, tmp_path / "elsewhere", tmp_path / "out", sweep_name="s", reason="x")


# ---------------------------------------------------------------- refusals

@pytest.mark.parametrize("cut", [0.5, -8], ids=["half", "gzip-trailer"])
def test_truncated_archive_is_refused(tmp_path, cut):
    m = _pack(_repo(tmp_path), tmp_path / "out")
    data = Path(m["archive"]).read_bytes()
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(data[: int(len(data) * cut)] if cut > 0 else data[:cut])
    with pytest.raises(OutputsArchiveError, match="truncated or corrupt"):
        read_outputs_archive(bad)


def test_changed_file_is_refused(tmp_path):
    m = _pack(_repo(tmp_path), tmp_path / "out")
    bad = tmp_path / "bad.tar.gz"
    target = "results/sweeps/s/sweep.json"
    _rewrite(Path(m["archive"]), bad, lambda n, d: [(n, b'{"x": 1}\n' if n == target else d)])
    with pytest.raises(OutputsArchiveError, match="1 changed"):
        read_outputs_archive(bad)


def test_missing_file_is_refused(tmp_path):
    m = _pack(_repo(tmp_path), tmp_path / "out")
    bad = tmp_path / "bad.tar.gz"
    _rewrite(Path(m["archive"]), bad, lambda n, d: [] if n.endswith("progress.jsonl") else [(n, d)])
    with pytest.raises(OutputsArchiveError, match="1 missing"):
        read_outputs_archive(bad)


def test_extra_file_is_refused(tmp_path):
    m = _pack(_repo(tmp_path), tmp_path / "out")
    bad = tmp_path / "bad.tar.gz"
    _rewrite(Path(m["archive"]), bad, lambda n, d: [(n, d)] + (
        [("results/sweeps/s/extra.json", b"{}")] if n.endswith("sweep.json") else []))
    with pytest.raises(OutputsArchiveError, match="not in the manifest"):
        read_outputs_archive(bad)


@pytest.mark.parametrize("name", ["../escape.json", "/abs.json", "src/fsad/x.py"])
def test_members_outside_the_output_dirs_are_refused(tmp_path, name):
    m = _pack(_repo(tmp_path), tmp_path / "out")
    bad = tmp_path / "bad.tar.gz"
    _rewrite(Path(m["archive"]), bad, lambda n, d: [(n, d)] + ([(name, b"x")] if n == MANIFEST_NAME else []))
    with pytest.raises(OutputsArchiveError, match="not a relative path"):
        read_outputs_archive(bad)


def test_archive_without_a_manifest_is_refused_with_a_hint(tmp_path):
    """The tar.gz notebook 02 wrote before issue #13 has no manifest."""
    old = tmp_path / "s_outputs.tar.gz"
    with tarfile.open(old, "w:gz") as tar:
        tar.add(_repo(tmp_path) / "results", arcname="results")
    with pytest.raises(OutputsArchiveError, match="fewshot-anomaly-dino folder"):
        read_outputs_archive(old)


def test_not_gzip_is_refused(tmp_path):
    bad = tmp_path / "s_outputs.tar.gz"
    bad.write_bytes(b"not an archive")
    with pytest.raises(OutputsArchiveError, match="truncated or corrupt"):
        read_outputs_archive(bad)


# ----------------------------------------------------------------- restore

def test_restore_from_the_archive(tmp_path):
    m = _pack(_repo(tmp_path), tmp_path / "out")
    dest = tmp_path / "fresh"
    (dest / "results/manifests/mvtec_ad/screw").mkdir(parents=True)
    (dest / "results/manifests/mvtec_ad/screw/k1_random_seed1000.json").write_text('{"support": []}\n')
    r = restore_from(Path(m["archive"]), dest)
    assert r["verified"] is True and r["kind"] == "archive"
    assert (r["copied"], r["identical"]) == (len(FILES) - 1, 1)
    for rel, text in FILES.items():
        assert (dest / rel).read_text() == text


def test_restore_from_a_folder_holding_one_archive(tmp_path):
    _pack(_repo(tmp_path), tmp_path / "out")
    r = restore_from(tmp_path / "out", tmp_path / "fresh")
    assert r["kind"] == "archive" and r["copied"] == len(FILES)


def test_restore_refuses_a_truncated_archive_and_copies_nothing(tmp_path):
    m = _pack(_repo(tmp_path), tmp_path / "out")
    data = Path(m["archive"]).read_bytes()
    Path(m["archive"]).write_bytes(data[: len(data) // 2])
    with pytest.raises(OutputsArchiveError):
        restore_from(Path(m["archive"]), tmp_path / "fresh")
    assert not (tmp_path / "fresh").exists()


def test_restore_from_an_archive_never_overwrites(tmp_path):
    m = _pack(_repo(tmp_path), tmp_path / "out")
    dest = tmp_path / "fresh"
    (dest / "results/sweeps/s").mkdir(parents=True)
    (dest / "results/sweeps/s/progress.jsonl").write_text("different\n")
    with pytest.raises(RuntimeError, match="differ"):
        restore_from(Path(m["archive"]), dest)
    assert (dest / "results/sweeps/s/progress.jsonl").read_text() == "different\n"
    assert not (dest / "results/sweeps/s/sweep.json").exists()


def test_restore_from_an_unpacked_archive_is_verified(tmp_path):
    """In case Kaggle unpacks the archive in a Notebook Output input."""
    m = _pack(_repo(tmp_path), tmp_path / "out")
    unpacked = tmp_path / "unpacked"
    with tarfile.open(m["archive"]) as tar:
        tar.extractall(unpacked, filter="data")
    assert verify_outputs_tree(unpacked)["n_files"] == len(FILES)
    r = restore_from(unpacked, tmp_path / "fresh")
    assert r["kind"] == "unpacked archive" and r["verified"] and r["copied"] == len(FILES)
    (unpacked / "results/sweeps/s/sweep.json").unlink()                 # cut short
    with pytest.raises(OutputsArchiveError, match="1 missing"):
        restore_from(unpacked, tmp_path / "fresh2")
    assert not (tmp_path / "fresh2").exists()


def test_restore_from_a_saved_clone_still_works_unverified(tmp_path):
    """Output of notebook 02 before issue #13: the whole clone, no manifest."""
    clone = _repo(tmp_path)
    r = restore_from(clone, tmp_path / "fresh")
    assert r["verified"] is False and r["copied"] == len(FILES)
    assert restore_outputs(clone, tmp_path / "fresh") == {"copied": 0, "identical": len(FILES)}


def test_restore_refuses_ambiguous_or_empty_folders(tmp_path):
    repo = _repo(tmp_path)
    _pack(repo, tmp_path / "out")
    pack_outputs(repo, repo / "results/sweeps/s", tmp_path / "out", sweep_name="t", reason="x")
    with pytest.raises(RuntimeError, match="2 outputs archives"):
        restore_from(tmp_path / "out", tmp_path / "fresh")
    (tmp_path / "empty").mkdir()
    with pytest.raises(RuntimeError, match="no outputs archive"):
        restore_from(tmp_path / "empty", tmp_path / "fresh")
    with pytest.raises(RuntimeError, match="does not exist"):
        restore_from(tmp_path / "missing", tmp_path / "fresh")


def test_manifest_records_sizes_and_hashes(tmp_path):
    m = _pack(_repo(tmp_path), tmp_path / "out")
    with tarfile.open(m["archive"]) as tar:
        manifest = json.loads(tar.extractfile(tar.next()).read())
    entry = next(f for f in manifest["files"] if f["path"] == "results/sweeps/s/sweep.json")
    import hashlib
    assert entry == {"path": "results/sweeps/s/sweep.json", "bytes": 3,
                     "sha256": hashlib.sha256(b"{}\n").hexdigest()}
    assert gzip.decompress(Path(m["archive"]).read_bytes())                # a plain gzip stream
