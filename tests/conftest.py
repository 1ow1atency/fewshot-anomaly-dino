"""Tiny synthetic stand-ins for MVTec AD and VisA, built in a temp directory.

No real dataset is ever read by the test suite. These trees mimic the
distributed layouts (``docs/datasets.md`` §1.4 and §2.4) closely enough to
exercise the readers, sampler and integrity checker on CPU in well under a
second, including the awkward parts: single-channel images, uppercase ``.JPG``,
masks under a separate tree, and a VisA split file.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fsad.data.expected_counts import MVTecCounts, VisACounts

SIDE = 32

# category -> (train/good, test/good, {defect: n})
MVTEC_LAYOUT: dict[str, tuple[int, int, dict[str, int]]] = {
    "bottle": (6, 2, {"broken_large": 2, "contamination": 1}),
    "grid": (5, 2, {"bent": 2}),  # distributed as single-channel
}

# category -> (train normal, test normal, test anomalous)
VISA_LAYOUT: dict[str, tuple[int, int, int]] = {
    "candle": (6, 2, 2),
    "pcb1": (5, 2, 3),
}

VISA_HEADER = ["object", "split", "label", "image", "mask"]


def _rgb(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8), "RGB")


def _gray(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (SIDE, SIDE), dtype=np.uint8), "L")


def _mask() -> Image.Image:
    arr = np.zeros((SIDE, SIDE), dtype=np.uint8)
    arr[8:16, 8:16] = 255
    return Image.fromarray(arr, "L")


@dataclass
class FakeMVTec:
    root: Path
    expected: dict[str, MVTecCounts]


@dataclass
class FakeVisA:
    root: Path
    split_csv: Path
    rows: list[dict[str, str]]
    expected: dict[str, VisACounts]


def build_mvtec(root: Path) -> FakeMVTec:
    seed = 0
    expected = {}
    for cat, (n_train, n_good, defects) in MVTEC_LAYOUT.items():
        make = _gray if cat == "grid" else _rgb
        for n, d in ((n_train, root / cat / "train" / "good"), (n_good, root / cat / "test" / "good")):
            d.mkdir(parents=True)
            for i in range(n):
                make(seed := seed + 1).save(d / f"{i:03d}.png")
        for defect, n in defects.items():
            img_dir = root / cat / "test" / defect
            gt_dir = root / cat / "ground_truth" / defect
            img_dir.mkdir(parents=True)
            gt_dir.mkdir(parents=True)
            for i in range(n):
                make(seed := seed + 1).save(img_dir / f"{i:03d}.png")
                _mask().save(gt_dir / f"{i:03d}_mask.png")
        expected[cat] = MVTecCounts(n_train, n_good, sum(defects.values()), SIDE)
    return FakeMVTec(root, expected)


def build_visa(root: Path) -> FakeVisA:
    seed = 1000
    rows: list[dict[str, str]] = []
    expected = {}
    for cat, (n_train, n_test_normal, n_anom) in VISA_LAYOUT.items():
        normal_dir = root / cat / "Data" / "Images" / "Normal"
        anom_dir = root / cat / "Data" / "Images" / "Anomaly"
        mask_dir = root / cat / "Data" / "Masks" / "Anomaly"
        for d in (normal_dir, anom_dir, mask_dir):
            d.mkdir(parents=True)
        for i in range(n_train + n_test_normal):
            name = f"{i:04d}.JPG"
            _rgb(seed := seed + 1).save(normal_dir / name, format="JPEG")
            rows.append({
                "object": cat, "split": "train" if i < n_train else "test",
                "label": "normal", "image": f"{cat}/Data/Images/Normal/{name}", "mask": "",
            })
        for i in range(n_anom):
            _rgb(seed := seed + 1).save(anom_dir / f"{i:03d}.JPG", format="JPEG")
            _mask().save(mask_dir / f"{i:03d}.png")
            rows.append({
                "object": cat, "split": "test", "label": "anomaly",
                "image": f"{cat}/Data/Images/Anomaly/{i:03d}.JPG",
                "mask": f"{cat}/Data/Masks/Anomaly/{i:03d}.png",
            })
        expected[cat] = VisACounts(n_train, n_test_normal, n_anom)
    split_csv = root / "split_csv" / "1cls.csv"
    write_split_csv(split_csv, rows)
    return FakeVisA(root, split_csv, rows, expected)


def write_split_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=VISA_HEADER)
        writer.writeheader()
        writer.writerows(rows)
    return path


def leaky_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """The same split, but with one anomalous image moved into train -- what
    VisA's ``2cls_fewshot.csv`` does 240 times."""
    out = [dict(r) for r in rows]
    victim = next(r for r in out if r["label"] == "anomaly")
    victim["split"] = "train"
    return out


@pytest.fixture
def fake_mvtec(tmp_path: Path) -> FakeMVTec:
    return build_mvtec(tmp_path / "mvtec_anomaly_detection")


@pytest.fixture
def fake_visa(tmp_path: Path) -> FakeVisA:
    return build_visa(tmp_path / "VisA")
