"""Staging MVTec AD as one archive between the Kaggle notebooks (ADR-016),
on a tiny synthetic archive built from the fake dataset. Nothing is downloaded."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import io
import json
import shutil
import tarfile
from collections import namedtuple
from pathlib import Path

import pytest

from fsad.data.integrity import IntegrityReport, check_mvtec
from fsad.data.mvtec import MVTEC_CATEGORIES
from fsad.data.stage import (
    ARCHIVE_NAME,
    StageError,
    archive_footprint,
    check_free_space,
    find_mvtec,
    save_archive,
    stage_mvtec,
)
from fsad.utils.provenance import repo_root

Usage = namedtuple("Usage", "total used free")


def _archive_bytes(root: Path, *, wrap: str | None = None, skip: str | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tar:
        for cat in sorted(p for p in root.iterdir() if p.is_dir()):
            arc = f"{wrap}/{cat.name}" if wrap else cat.name
            tar.add(cat, arcname=arc, filter=lambda ti: None if skip and ti.name.endswith(skip) else ti)
    return buf.getvalue()


def _put_archive(search: Path, body: bytes, slug: str = "mvtec-ad-verified") -> Path:
    path = search / slug / "mvtec_data" / ARCHIVE_NAME
    path.parent.mkdir(parents=True)
    path.write_bytes(body)
    return path


def _stage(tmp_path, fake, body=None, **kw):
    """stage_mvtec on the fake dataset; expected MD5 and size default to ``body``'s."""
    kw.setdefault("expected_md5", hashlib.md5(body).hexdigest() if body is not None else "0" * 32)
    kw.setdefault("expected_bytes", len(body) if body is not None else 0)
    return stage_mvtec(tmp_path / "input", tmp_path / "scratch", expected=fake.expected,
                       categories=["bottle", "grid"], **kw)


def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def _nothing_extracted(tmp_path) -> bool:
    scratch = tmp_path / "scratch"
    return not scratch.exists() or not any(scratch.iterdir())


# ------------------------------------------------------------- archive case

@pytest.mark.parametrize("wrap", [None, "mvtec_anomaly_detection"], ids=["flat", "wrapped"])
def test_archive_is_verified_measured_extracted_and_checked(tmp_path, fake_mvtec, wrap):
    body = _archive_bytes(fake_mvtec.root, wrap=wrap)
    src = _put_archive(tmp_path / "input", body)
    report = _stage(tmp_path, fake_mvtec, body)
    target = tmp_path / "scratch" / "mvtec_anomaly_detection"
    assert report["ok"] is True and report["source"] == "archive" and report["source_path"] == str(src)
    assert report["archive_check"]["ok"] is True and report["integrity"]["ok"] is True
    assert report["integrity_inspected_images"] is True
    assert _files(target) == _files(fake_mvtec.root)
    assert report["footprint"]["files"] == len(_files(fake_mvtec.root))
    assert report["disk"]["required_bytes"] > report["footprint"]["member_bytes"]
    assert not target.is_symlink() and src.exists()                    # the input is read-only on Kaggle
    assert not list((tmp_path / "scratch").glob(".*partial"))


def test_wrong_md5_is_refused_before_extraction(tmp_path, fake_mvtec):
    body = _archive_bytes(fake_mvtec.root)
    _put_archive(tmp_path / "input", body)
    with pytest.raises(StageError, match="failed its check") as info:
        _stage(tmp_path, fake_mvtec, body, expected_md5="0" * 32)
    assert info.value.report["archive_check"]["ok"] is False
    assert "footprint" not in info.value.report and _nothing_extracted(tmp_path)


def test_truncated_archive_is_refused_by_size(tmp_path, fake_mvtec):
    body = _archive_bytes(fake_mvtec.root)
    _put_archive(tmp_path / "input", body[: len(body) // 2])
    with pytest.raises(StageError, match=f"expected {len(body)}"):
        _stage(tmp_path, fake_mvtec, body)
    assert _nothing_extracted(tmp_path)


@pytest.mark.parametrize("keep", [0.5, -1], ids=["half", "last-byte-missing"])
def test_truncated_archive_is_refused_even_if_size_and_md5_agreed(tmp_path, fake_mvtec, keep):
    """Defence in depth: reading the stream to its end catches a cut archive
    even if the recorded values described the cut file."""
    body = _archive_bytes(fake_mvtec.root)
    cut = body[: int(len(body) * keep)] if keep > 0 else body[:keep]
    _put_archive(tmp_path / "input", cut)
    with pytest.raises(StageError, match="truncated or corrupt") as info:
        _stage(tmp_path, fake_mvtec, cut)
    assert "disk" not in info.value.report and _nothing_extracted(tmp_path)


def test_insufficient_disk_space_is_refused_before_extraction(tmp_path, fake_mvtec):
    body = _archive_bytes(fake_mvtec.root)
    _put_archive(tmp_path / "input", body)
    with pytest.raises(StageError, match="not enough free disk") as info:
        _stage(tmp_path, fake_mvtec, body, disk_usage=lambda p: Usage(10**9, 10**9 - 4096, 4096))
    rep = info.value.report
    assert rep["disk"]["free_bytes"] == 4096 and rep["disk"]["required_bytes"] > 4096
    assert "Nothing was extracted" in str(info.value) and _nothing_extracted(tmp_path)


def test_free_space_boundary():
    assert check_free_space(Path("/"), 100, disk_usage=lambda p: Usage(0, 0, 100))["free_bytes"] == 100
    with pytest.raises(StageError):
        check_free_space(Path("/"), 101, disk_usage=lambda p: Usage(0, 0, 100))


def test_free_space_is_measured_on_an_existing_ancestor(tmp_path):
    seen = []
    check_free_space(tmp_path / "not" / "yet", 1, disk_usage=lambda p: seen.append(p) or Usage(0, 0, 10))
    assert seen == [tmp_path]


def test_footprint_counts_every_file(tmp_path, fake_mvtec):
    path = tmp_path / "a.tar.xz"
    path.write_bytes(_archive_bytes(fake_mvtec.root))
    fp = archive_footprint(path)
    sizes = [p.stat().st_size for p in fake_mvtec.root.rglob("*") if p.is_file()]
    assert fp["files"] == len(sizes) and fp["member_bytes"] == sum(sizes)
    assert fp["required_bytes"] >= fp["member_bytes"]


def test_archive_missing_files_fails_the_integrity_check(tmp_path, fake_mvtec):
    body = _archive_bytes(fake_mvtec.root, skip="001.png")
    _put_archive(tmp_path / "input", body)
    with pytest.raises(StageError, match="integrity check") as info:
        _stage(tmp_path, fake_mvtec, body)
    assert info.value.report["archive_check"]["ok"] is True
    assert info.value.report["integrity"]["ok"] is False and info.value.report["ok"] is False


def test_archive_is_preferred_over_an_extracted_tree(tmp_path, fake_mvtec):
    body = _archive_bytes(fake_mvtec.root)
    _put_archive(tmp_path / "input", body)
    shutil.copytree(fake_mvtec.root, tmp_path / "input" / "other" / "mvtec_anomaly_detection")
    report = _stage(tmp_path, fake_mvtec, body)
    assert report["source"] == "archive" and len(report["ignored_trees"]) == 1


# --------------------------------------------------------- extracted case

def test_already_extracted_tree_is_linked_and_fully_checked(tmp_path, fake_mvtec):
    tree = tmp_path / "input" / "mvtec-ad-verified" / "mvtec_data" / "mvtec_anomaly_detection"
    shutil.copytree(fake_mvtec.root, tree)
    report = _stage(tmp_path, fake_mvtec)
    target = tmp_path / "scratch" / "mvtec_anomaly_detection"
    assert report["ok"] is True and report["source"] == "extracted_tree"
    assert target.is_symlink() and target.resolve() == tree.resolve()
    assert report["integrity"]["ok"] is True and report["integrity_inspected_images"] is True
    assert "archive_check" not in report and "no MD5" in report["note"]


def test_truncated_extracted_tree_is_refused(tmp_path, fake_mvtec):
    """The failure that started this: a tree cut short by the 500-file limit."""
    tree = tmp_path / "input" / "slug" / "mvtec_anomaly_detection"
    shutil.copytree(fake_mvtec.root, tree)
    (tree / "bottle" / "train" / "good" / "000.png").unlink()
    with pytest.raises(StageError, match="integrity check") as info:
        _stage(tmp_path, fake_mvtec)
    assert "bottle/train/good: expected 6, found 5" in str(info.value)
    assert info.value.report["source"] == "extracted_tree"


# --------------------------------------------------------------- finding

def test_two_archives_are_ambiguous(tmp_path, fake_mvtec):
    body = _archive_bytes(fake_mvtec.root)
    _put_archive(tmp_path / "input", body, "a")
    _put_archive(tmp_path / "input", body, "b")
    with pytest.raises(StageError, match="2 copies"):
        _stage(tmp_path, fake_mvtec, body)


def test_two_trees_without_an_archive_are_ambiguous(tmp_path, fake_mvtec):
    for slug in ("a", "b"):
        shutil.copytree(fake_mvtec.root, tmp_path / "input" / slug / "mvtec_anomaly_detection")
    with pytest.raises(StageError, match="2 extracted"):
        _stage(tmp_path, fake_mvtec)


def test_nothing_found_lists_what_is_there(tmp_path, fake_mvtec):
    (tmp_path / "input" / "slug").mkdir(parents=True)
    (tmp_path / "input" / "slug" / "readme.txt").write_text("x")
    with pytest.raises(StageError, match="neither") as info:
        _stage(tmp_path, fake_mvtec)
    assert "slug/readme.txt" in str(info.value)


def test_missing_search_root(tmp_path, fake_mvtec):
    with pytest.raises(StageError, match="not a directory"):
        _stage(tmp_path, fake_mvtec)


def test_existing_staged_dataset_is_never_overwritten(tmp_path, fake_mvtec):
    body = _archive_bytes(fake_mvtec.root)
    _put_archive(tmp_path / "input", body)
    keep = tmp_path / "scratch" / "mvtec_anomaly_detection" / "keep.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("x")
    with pytest.raises(StageError, match="never overwritten"):
        _stage(tmp_path, fake_mvtec, body)
    assert keep.read_text() == "x"


def test_find_does_not_descend_into_a_tree_or_hidden_dirs(tmp_path, fake_mvtec):
    shutil.copytree(fake_mvtec.root, tmp_path / "s" / "tree")
    (tmp_path / "s" / "tree" / ARCHIVE_NAME).write_bytes(b"")          # at the tree's top: found
    (tmp_path / "s" / "tree" / "bottle" / ARCHIVE_NAME).write_bytes(b"")  # inside it: not searched
    (tmp_path / "s" / ".hidden").mkdir()
    (tmp_path / "s" / ".hidden" / ARCHIVE_NAME).write_bytes(b"")
    archives, trees = find_mvtec(tmp_path / "s")
    assert trees == [tmp_path / "s" / "tree"]
    assert archives == [tmp_path / "s" / "tree" / ARCHIVE_NAME]


# ------------------------------------------------------- save_archive (01)

def _integrity_json(path: Path, *, ok: bool = True, categories=MVTEC_CATEGORIES) -> Path:
    rep = IntegrityReport("mvtec_ad", "/tmp/scratch/mvtec_anomaly_detection")
    for c in categories:
        rep.count(f"{c}/train/good", 1, 1 if ok else 0)
    path.write_text(json.dumps({"ok": rep.ok, "reports": [rep.to_dict()]}))
    return path


def test_save_archive_moves_and_rechecks(tmp_path):
    body = b"pretend archive"
    src = tmp_path / "work" / ARCHIVE_NAME
    src.parent.mkdir()
    src.write_bytes(body)
    out = tmp_path / "working" / "mvtec_data"
    rep = save_archive(src, out, integrity_report=_integrity_json(tmp_path / "i.json"),
                       expected_md5=hashlib.md5(body).hexdigest(), expected_bytes=len(body))
    assert (out / ARCHIVE_NAME).read_bytes() == body and not src.exists()
    assert rep["check"]["ok"] is True and rep["check"]["root"] == str(out / ARCHIVE_NAME)
    assert [p.name for p in out.iterdir()] == [ARCHIVE_NAME]


@pytest.mark.parametrize("case", ["failed", "partial", "unreadable"])
def test_save_archive_needs_a_full_passing_integrity_report(tmp_path, case):
    src = tmp_path / ARCHIVE_NAME
    src.write_bytes(b"x")
    report = tmp_path / "i.json"
    if case == "failed":
        _integrity_json(report, ok=False)
    elif case == "partial":
        _integrity_json(report, categories=("bottle", "grid"))
    with pytest.raises(StageError, match="integrity report"):
        save_archive(src, tmp_path / "out", integrity_report=report, expected_md5=hashlib.md5(b"x").hexdigest(),
                     expected_bytes=1)
    assert src.exists() and not (tmp_path / "out").exists()


def test_save_archive_refuses_a_copy_that_fails_its_check(tmp_path):
    src = tmp_path / "work" / ARCHIVE_NAME
    src.parent.mkdir()
    src.write_bytes(b"x")
    out = tmp_path / "out"
    with pytest.raises(StageError, match="failed its check"):
        save_archive(src, out, integrity_report=_integrity_json(tmp_path / "i.json"),
                     expected_md5="0" * 32, expected_bytes=1)
    assert list(out.iterdir()) == []                                    # no archive, no .part


def test_save_archive_never_overwrites(tmp_path):
    src = tmp_path / "work" / ARCHIVE_NAME
    src.parent.mkdir()
    src.write_bytes(b"x")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / ARCHIVE_NAME).write_bytes(b"old")
    with pytest.raises(StageError, match="never overwritten"):
        save_archive(src, tmp_path / "out", integrity_report=_integrity_json(tmp_path / "i.json"),
                     expected_md5=hashlib.md5(b"x").hexdigest(), expected_bytes=1)
    assert (tmp_path / "out" / ARCHIVE_NAME).read_bytes() == b"old" and src.exists()


# --------------------------------------------------------------- script

def _script():
    spec = importlib.util.spec_from_file_location("stage_mvtec", repo_root() / "scripts" / "stage_mvtec.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _prepare_args(tmp_path):
    return ["prepare", "--search", str(tmp_path / "input"), "--data-root", str(tmp_path / "scratch"),
            "--config", str(repo_root() / "configs" / "data.yaml"), "--json-out", str(tmp_path / "r.json")]


def test_script_writes_the_report_when_staging_fails(tmp_path, capsys):
    (tmp_path / "input").mkdir()
    assert _script().main(_prepare_args(tmp_path)) == 1
    rep = json.loads((tmp_path / "r.json").read_text())
    assert rep["ok"] is False and "neither" in rep["error"] and "git_commit" in rep
    assert "error:" in capsys.readouterr().err


def test_script_stages_and_reports(tmp_path, fake_mvtec, monkeypatch):
    body = _archive_bytes(fake_mvtec.root)
    _put_archive(tmp_path / "input", body)
    mod = _script()
    monkeypatch.setattr(mod, "stage_mvtec", functools.partial(
        stage_mvtec, expected=fake_mvtec.expected, categories=["bottle", "grid"],
        expected_md5=hashlib.md5(body).hexdigest(), expected_bytes=len(body)))
    assert mod.main(_prepare_args(tmp_path)) == 0
    rep = json.loads((tmp_path / "r.json").read_text())
    assert rep["ok"] is True and rep["source"] == "archive"
    assert check_mvtec(tmp_path / "scratch" / "mvtec_anomaly_detection", expected=fake_mvtec.expected,
                       categories=["bottle", "grid"]).ok
