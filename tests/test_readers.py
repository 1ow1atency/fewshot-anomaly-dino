"""MVTec AD and VisA readers, on the synthetic trees from ``conftest.py``."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from fsad.data.mvtec import MVTEC_CATEGORIES, MVTEC_OBJECTS, MVTEC_TEXTURES, MVTecAD
from fsad.data.samples import (
    ANOMALOUS,
    NORMAL,
    DataRootError,
    DatasetLayoutError,
    SplitLeakageError,
    data_root,
)
from fsad.data.visa import VISA_1CLS_SHA256, VISA_CATEGORIES, VisA
from tests.conftest import MVTEC_LAYOUT, VISA_LAYOUT, leaky_rows, write_split_csv


# ------------------------------------------------------------------ DATA_ROOT

def test_data_root_unset_names_the_variable(monkeypatch):
    monkeypatch.delenv("DATA_ROOT", raising=False)
    with pytest.raises(DataRootError, match="DATA_ROOT"):
        data_root()


def test_data_root_must_be_a_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "missing"))
    with pytest.raises(DataRootError):
        data_root()


def test_from_data_root(monkeypatch, fake_mvtec, fake_visa):
    monkeypatch.setenv("DATA_ROOT", str(fake_mvtec.root.parent))
    assert MVTecAD.from_data_root("mvtec_anomaly_detection").root == fake_mvtec.root
    v = VisA.from_data_root("VisA", "split_csv/1cls.csv", expected_sha256=None)
    assert v.root == fake_visa.root
    with pytest.raises(DataRootError):
        MVTecAD.from_data_root("no_such_subdir")


# ------------------------------------------------------------------ MVTec AD

def test_mvtec_category_lists():
    assert len(MVTEC_CATEGORIES) == 15
    assert len(MVTEC_TEXTURES) == 5 and len(MVTEC_OBJECTS) == 10
    assert set(MVTEC_TEXTURES) | set(MVTEC_OBJECTS) == set(MVTEC_CATEGORIES)


@pytest.mark.parametrize("category", list(MVTEC_LAYOUT))
def test_mvtec_counts_and_fields(fake_mvtec, category):
    n_train, n_good, defects = MVTEC_LAYOUT[category]
    reader = MVTecAD(fake_mvtec.root)

    train = reader.samples(category, "train")
    test = reader.samples(category, "test")
    assert len(train) == n_train
    assert len(test) == n_good + sum(defects.values())
    assert reader.samples(category) == train + test

    for s in train:
        assert s.label == NORMAL and s.split == "train" and s.mask_path is None
        assert s.defect_type == "good" and s.is_train_good
    for s in test:
        assert s.split == "test" and not s.is_train_good
        assert s.category == category
        assert s.image_path.is_absolute() and s.image_path.is_file()
        assert s.relpath == s.image_path.relative_to(fake_mvtec.root.resolve()).as_posix()
        if s.defect_type == "good":
            assert s.label == NORMAL and s.mask_path is None
        else:
            assert s.label == ANOMALOUS
            assert s.defect_type in defects
            assert s.mask_path == (
                fake_mvtec.root / category / "ground_truth" / s.defect_type
                / f"{Path(s.relpath).stem}_mask.png"
            ).resolve()

    assert reader.train_good(category) == train
    assert [s.relpath for s in train] == sorted(s.relpath for s in train)


def test_mvtec_unknown_category(fake_mvtec):
    with pytest.raises(ValueError, match="unknown MVTec AD category"):
        MVTecAD(fake_mvtec.root).samples("Bottle")


def test_mvtec_bad_split_name(fake_mvtec):
    with pytest.raises(ValueError):
        MVTecAD(fake_mvtec.root).samples("bottle", "val")


def test_mvtec_missing_category_dir(fake_mvtec):
    with pytest.raises(DatasetLayoutError, match="category directory missing"):
        MVTecAD(fake_mvtec.root).samples("cable")


def test_mvtec_refuses_non_good_training_dir(fake_mvtec):
    shutil.copytree(
        fake_mvtec.root / "bottle" / "test" / "broken_large",
        fake_mvtec.root / "bottle" / "train" / "broken_large",
    )
    with pytest.raises(DatasetLayoutError, match="only 'good'"):
        MVTecAD(fake_mvtec.root).train_good("bottle")


def test_mvtec_refuses_missing_mask(fake_mvtec):
    (fake_mvtec.root / "bottle" / "ground_truth" / "contamination" / "000_mask.png").unlink()
    with pytest.raises(DatasetLayoutError, match="has no mask"):
        MVTecAD(fake_mvtec.root).test_samples("bottle")


def test_mvtec_ignores_non_image_files(fake_mvtec):
    (fake_mvtec.root / "bottle" / "train" / "good" / "Thumbs.db").write_text("x")
    assert len(MVTecAD(fake_mvtec.root).train_good("bottle")) == MVTEC_LAYOUT["bottle"][0]


# ---------------------------------------------------------------------- VisA

def test_visa_category_list():
    assert len(VISA_CATEGORIES) == 12


@pytest.mark.parametrize("category", list(VISA_LAYOUT))
def test_visa_counts_and_fields(fake_visa, category):
    n_train, n_test_normal, n_anom = VISA_LAYOUT[category]
    reader = VisA(fake_visa.root, fake_visa.split_csv, expected_sha256=None)

    train = reader.samples(category, "train")
    test = reader.samples(category, "test")
    assert len(train) == n_train
    assert sum(s.label == NORMAL for s in test) == n_test_normal
    assert sum(s.label == ANOMALOUS for s in test) == n_anom
    assert reader.train_good(category) == train
    assert all(s.is_train_good for s in train)

    for s in test:
        if s.label == ANOMALOUS:
            assert s.mask_path is not None and s.mask_path.is_file()
            assert s.defect_type == "anomaly"
        else:
            assert s.mask_path is None and s.defect_type == "good"
    for s in train + test:
        assert s.image_path.suffix == ".JPG"
        assert (fake_visa.root / s.relpath).resolve() == s.image_path

    assert reader.categories == tuple(VISA_LAYOUT)


def test_visa_relative_split_path_resolves_against_root(fake_visa):
    reader = VisA(fake_visa.root, "split_csv/1cls.csv", expected_sha256=None)
    assert reader.split_csv == fake_visa.split_csv


def test_visa_refuses_anomaly_in_train(fake_visa):
    """The headline guard: a split file with an anomalous training image is
    refused, even though it is named 1cls.csv and no hash check is requested."""
    write_split_csv(fake_visa.split_csv, leaky_rows(fake_visa.rows))
    with pytest.raises(SplitLeakageError, match="anomalous image"):
        VisA(fake_visa.root, fake_visa.split_csv, expected_sha256=None)


def test_visa_refuses_leaky_split_under_any_name(fake_visa):
    path = write_split_csv(fake_visa.root / "split_csv" / "2cls_fewshot.csv", leaky_rows(fake_visa.rows))
    with pytest.raises(SplitLeakageError):
        VisA(fake_visa.root, path, expected_sha256=None)


def test_visa_default_hash_rejects_a_non_official_file(fake_visa):
    assert VISA_1CLS_SHA256  # the default is the official file's hash
    with pytest.raises(DatasetLayoutError, match="SHA-256"):
        VisA(fake_visa.root, fake_visa.split_csv)


def test_visa_bad_header(fake_visa):
    fake_visa.split_csv.write_text("object,split,label,image\ncandle,train,normal,x.JPG\n")
    with pytest.raises(DatasetLayoutError, match="columns"):
        VisA(fake_visa.root, fake_visa.split_csv, expected_sha256=None)


def test_visa_missing_image(fake_visa):
    (fake_visa.root / fake_visa.rows[0]["image"]).unlink()
    with pytest.raises(DatasetLayoutError, match="image not found"):
        VisA(fake_visa.root, fake_visa.split_csv, expected_sha256=None)


def test_visa_anomaly_without_mask(fake_visa):
    rows = [dict(r) for r in fake_visa.rows]
    next(r for r in rows if r["label"] == "anomaly")["mask"] = ""
    write_split_csv(fake_visa.split_csv, rows)
    with pytest.raises(DatasetLayoutError, match="no mask"):
        VisA(fake_visa.root, fake_visa.split_csv, expected_sha256=None)


@pytest.mark.parametrize(("column", "value"), [("object", "Candles"), ("split", "val"), ("label", "bad")])
def test_visa_unknown_values(fake_visa, column, value):
    rows = [dict(r) for r in fake_visa.rows]
    rows[0][column] = value
    write_split_csv(fake_visa.split_csv, rows)
    with pytest.raises(DatasetLayoutError, match="unknown"):
        VisA(fake_visa.root, fake_visa.split_csv, expected_sha256=None)


def test_visa_missing_split_file(fake_visa):
    with pytest.raises(DatasetLayoutError, match="split file not found"):
        VisA(fake_visa.root, "split_csv/nope.csv", expected_sha256=None)


def test_visa_category_absent_from_split(fake_visa):
    reader = VisA(fake_visa.root, fake_visa.split_csv, expected_sha256=None)
    with pytest.raises(DatasetLayoutError, match="no rows"):
        reader.samples("cashew")
