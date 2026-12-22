"""Integrity checker, expected counts, and the check_datasets CLI."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re

import pytest
import yaml

from fsad.data.expected_counts import (
    MVTEC_AD_ARCHIVE_MD5,
    MVTEC_EXPECTED,
    VISA_1CLS_EXPECTED,
)
from fsad.data.integrity import (
    IntegrityError,
    check_mvtec,
    check_visa,
    md5_file,
    verify_mvtec_archive,
)
from fsad.data.mvtec import MVTEC_CATEGORIES
from fsad.data.visa import VISA_1CLS_SHA256, VISA_CATEGORIES
from fsad.utils.provenance import repo_root
from tests.conftest import MVTEC_LAYOUT, VISA_LAYOUT, leaky_rows, write_split_csv

DOC = (repo_root() / "docs" / "datasets.md").read_text()


def _rows(pattern: str) -> list[tuple[str, ...]]:
    return [m.groups() for m in re.finditer(pattern, DOC, re.MULTILINE)]


def _int(s: str) -> int:
    return int(s.replace(",", ""))


# ------------------------------------------- expected counts == the docs

def test_mvtec_expected_counts_match_docs():
    rows = _rows(r"^\| [^|]+ \| `(\w+)` \| (\d+) \| (\d+) \| (\d+) \| \d+ \| \d+ \| (\d+) \|$")
    parsed = {name: tuple(map(int, nums)) for name, *nums in rows}
    assert set(parsed) == set(MVTEC_CATEGORIES)
    for cat, c in MVTEC_EXPECTED.items():
        assert (c.train, c.test_good, c.test_defective, c.side_length) == parsed[cat], cat
    assert sum(c.train for c in MVTEC_EXPECTED.values()) == 3629
    assert sum(c.test_good for c in MVTEC_EXPECTED.values()) == 467
    assert sum(c.test_defective for c in MVTEC_EXPECTED.values()) == 1258


def test_visa_expected_counts_match_docs():
    rows = _rows(r"^\| `(\w+)` \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \|$")
    parsed = {name: tuple(map(_int, nums)) for name, *nums in rows}
    assert set(parsed) == set(VISA_CATEGORIES)
    for cat, c in VISA_1CLS_EXPECTED.items():
        assert (c.train_normal, c.test_normal, c.test_anomalous, c.masks) == parsed[cat], cat
    assert sum(c.train_normal for c in VISA_1CLS_EXPECTED.values()) == 8659
    assert sum(c.test_normal for c in VISA_1CLS_EXPECTED.values()) == 962
    assert sum(c.test_anomalous for c in VISA_1CLS_EXPECTED.values()) == 1200


def test_visa_raw_counts_agree_with_split_counts():
    """The raw-directory table (§2.2) and the 1cls split (§2.5) describe the same
    files; normal images must add up."""
    rows = _rows(r"^\| [^|]+ \| `(\w+)` \| ([\d,]+) \| ([\d,]+) \| \d+ \| [^|]+ \|$")
    raw = {name: (_int(n), _int(a)) for name, n, a in rows}
    for cat, c in VISA_1CLS_EXPECTED.items():
        assert raw[cat] == (c.train_normal + c.test_normal, c.test_anomalous), cat


def test_hashes_match_docs_and_config():
    assert MVTEC_AD_ARCHIVE_MD5 in DOC
    cfg = yaml.safe_load((repo_root() / "configs" / "data.yaml").read_text())
    assert cfg["data"]["visa"]["split_csv_sha256"] == VISA_1CLS_SHA256


# ------------------------------------------------------------------- MVTec

def _mvtec(fake, **kw):
    return check_mvtec(fake.root, expected=fake.expected, categories=list(MVTEC_LAYOUT), **kw)


def test_clean_mvtec_copy_passes(fake_mvtec):
    report = _mvtec(fake_mvtec, inspect_images=True)
    assert report.ok, report.summary()
    assert len(report.counts) == 4 * len(MVTEC_LAYOUT)
    report.raise_if_failed()


def test_real_counts_flag_a_tiny_copy(fake_mvtec):
    report = check_mvtec(fake_mvtec.root, categories=["bottle"])
    assert not report.ok
    assert any("bottle/train/good: expected 209, found 6" in f for f in report.failures)
    with pytest.raises(IntegrityError):
        report.raise_if_failed()


def test_full_check_reports_missing_categories(fake_mvtec):
    report = check_mvtec(fake_mvtec.root)
    assert sum("category directory missing" in p for p in report.problems) == 13


def test_removed_mask_is_flagged(fake_mvtec):
    (fake_mvtec.root / "bottle" / "ground_truth" / "broken_large" / "001_mask.png").unlink()
    report = _mvtec(fake_mvtec)
    assert not report.ok
    assert any("no mask for bottle/test/broken_large/001.png" in p for p in report.problems)
    assert any("ground_truth masks: expected 3, found 2" in f for f in report.failures)


def test_all_problems_reported_in_one_pass(fake_mvtec):
    (fake_mvtec.root / "bottle" / "ground_truth" / "broken_large" / "001_mask.png").unlink()
    (fake_mvtec.root / "grid" / "test" / "good" / "000.png").unlink()
    (fake_mvtec.root / "bottle" / "train" / "bad").mkdir()
    failures = _mvtec(fake_mvtec).failures
    assert any("bottle" in f and "mask" in f for f in failures)
    assert any("grid/test/good" in f for f in failures)
    assert any("train/bad" in f for f in failures)


def test_reencoded_image_is_flagged(fake_mvtec):
    good = fake_mvtec.root / "bottle" / "train" / "good"
    (good / "000.png").rename(good / "000.jpg")
    report = _mvtec(fake_mvtec)
    assert any("non-.png image" in p for p in report.problems)


def test_side_length_checked_when_inspecting(fake_mvtec):
    from dataclasses import replace

    fake_mvtec.expected["bottle"] = replace(fake_mvtec.expected["bottle"], side_length=900)
    report = _mvtec(fake_mvtec, inspect_images=True)
    assert any("expected 900x900" in p for p in report.problems)


def test_rgb_converted_grayscale_category_is_noted_not_failed(fake_mvtec):
    from PIL import Image

    path = fake_mvtec.root / "grid" / "train" / "good" / "000.png"
    Image.open(path).convert("RGB").save(path)
    report = _mvtec(fake_mvtec, inspect_images=True)
    assert report.ok
    assert any("grid" in n and "multi-channel" in n for n in report.notes)


# -------------------------------------------------------------------- VisA

def _visa(fake, **kw):
    return check_visa(fake.root, fake.split_csv, expected=fake.expected,
                      expected_sha256=None, categories=list(VISA_LAYOUT), **kw)


def test_clean_visa_copy_passes(fake_visa):
    report = _visa(fake_visa, inspect_images=True)
    assert report.ok, report.summary()


def test_leaky_split_is_flagged(fake_visa):
    write_split_csv(fake_visa.split_csv, leaky_rows(fake_visa.rows))
    report = _visa(fake_visa)
    assert not report.ok
    assert any("anomalous image(s) to train" in p for p in report.problems)


def test_official_hash_checked_by_default(fake_visa):
    report = check_visa(fake_visa.root, fake_visa.split_csv, expected=fake_visa.expected,
                        categories=list(VISA_LAYOUT))
    assert any("SHA-256" in p for p in report.problems)


def test_lowercase_jpg_is_flagged(fake_visa):
    normal = fake_visa.root / "candle" / "Data" / "Images" / "Normal"
    (normal / "0000.JPG").rename(normal / "0000.jpg")
    report = _visa(fake_visa)
    assert any("not uppercase .JPG" in p for p in report.problems)
    assert any("Images/Normal .JPG: expected 8, found 7" in f for f in report.failures)
    # Deliberately no assertion that the split file's "0000.JPG" is now missing:
    # on a case-insensitive filesystem (macOS by default) it still resolves to
    # "0000.jpg", while on Linux it does not. The extension check reads names
    # from the directory listing, so it catches the change on both.


def test_missing_mask_file_is_flagged(fake_visa):
    (fake_visa.root / "pcb1" / "Data" / "Masks" / "Anomaly" / "000.png").unlink()
    report = _visa(fake_visa)
    assert any("mask listed in split file not found" in p for p in report.problems)


def test_split_count_mismatch_is_flagged(fake_visa):
    rows = [r for r in fake_visa.rows if r["image"] != fake_visa.rows[0]["image"]]
    write_split_csv(fake_visa.split_csv, rows)
    report = _visa(fake_visa)
    assert any("candle split train/normal: expected 6, found 5" in f for f in report.failures)


# ----------------------------------------------------------------- archive

def test_md5_file(tmp_path):
    data = bytes(range(256)) * 5000
    path = tmp_path / "blob"
    path.write_bytes(data)
    assert md5_file(path, chunk_size=1000) == hashlib.md5(data).hexdigest()


def test_archive_verification(tmp_path):
    path = tmp_path / "mvtec_anomaly_detection.tar.xz"
    path.write_bytes(b"not really an archive")
    good = verify_mvtec_archive(path, expected_md5=hashlib.md5(b"not really an archive").hexdigest(),
                                expected_bytes=21)
    assert good.ok and any("computed MD5" in n for n in good.notes)

    bad = verify_mvtec_archive(path)  # defaults: the real ETag and size
    assert not bad.ok
    assert any("bytes, expected 5264982680" in p for p in bad.problems)
    assert any("differs from the recorded ETag" in p for p in bad.problems)
    assert not verify_mvtec_archive(tmp_path / "absent.tar.xz").ok


# --------------------------------------------------------------------- CLI

def _load_cli():
    spec = importlib.util.spec_from_file_location("check_datasets", repo_root() / "scripts" / "check_datasets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_without_data_root_names_the_variable(monkeypatch, capsys):
    monkeypatch.delenv("DATA_ROOT", raising=False)
    monkeypatch.chdir(repo_root())
    assert _load_cli().main(["--dataset", "mvtec"]) == 2
    assert "DATA_ROOT" in capsys.readouterr().err


def test_cli_fails_on_a_tiny_copy_and_writes_json(monkeypatch, fake_mvtec, tmp_path):
    monkeypatch.setenv("DATA_ROOT", str(fake_mvtec.root.parent))
    monkeypatch.chdir(repo_root())
    out = tmp_path / "report.json"
    code = _load_cli().main(["--dataset", "mvtec", "--categories", "bottle", "--json-out", str(out)])
    assert code == 1
    report = json.loads(out.read_text())
    assert report["ok"] is False
    assert re.fullmatch(r"[0-9a-f]{40}", report["git_commit"])
    assert report["reports"][0]["dataset"] == "mvtec_ad"
