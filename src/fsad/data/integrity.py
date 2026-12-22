"""Dataset integrity checks, per ``docs/datasets.md`` §6.3.

Run before experiments, against whatever copy of a dataset is in use. Unlike
the readers, which raise at the first problem, a check **collects every
problem** into an :class:`IntegrityReport`, so one pass shows everything wrong
with a copy. Call :meth:`IntegrityReport.raise_if_failed` to turn a failed report
into an exception.

What is checked:

- **MVTec AD**: category directories; per-category counts of ``train/good``,
  ``test/good`` and defective test images against Table 1 of the paper; one mask
  per defective image and none for ``test/good``; ``.png`` throughout.
  Optionally: side lengths, single-channel categories, and mask/image size.
- **VisA**: identity of the split file (SHA-256); the leakage rule (no anomalous
  image in ``train``); per-category split counts against ``1cls.csv``; that every
  referenced file exists; raw directory counts; uppercase ``.JPG`` images and
  ``.png`` masks. Optionally: mask/image size.
- **MVTec AD archive**: size and MD5 against the ETag recorded in
  ``docs/datasets.md`` §1.6 (a strong hint, not an official checksum).
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from fsad.data.expected_counts import (
    MVTEC_AD_ARCHIVE_BYTES,
    MVTEC_AD_ARCHIVE_MD5,
    MVTEC_EXPECTED,
    VISA_1CLS_EXPECTED,
    MVTecCounts,
    VisACounts,
)
from fsad.data.mvtec import MVTEC_CATEGORIES, MVTEC_GRAYSCALE
from fsad.data.samples import DataError, SplitLeakageError
from fsad.data.visa import (
    VISA_1CLS_SHA256,
    VISA_CATEGORIES,
    VISA_SPLIT_COLUMNS,
    check_split_rows,
)
from fsad.utils.provenance import sha256_file

__all__ = [
    "CountCheck",
    "IntegrityError",
    "IntegrityReport",
    "check_mvtec",
    "check_visa",
    "md5_file",
    "verify_mvtec_archive",
]


class IntegrityError(DataError):
    """A dataset copy failed its integrity check."""


@dataclass(frozen=True)
class CountCheck:
    name: str
    expected: int
    actual: int

    @property
    def ok(self) -> bool:
        return self.expected == self.actual


@dataclass
class IntegrityReport:
    dataset: str
    root: str
    counts: list[CountCheck] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    """Observations that are not failures, e.g. a copy already converted to RGB."""

    @property
    def ok(self) -> bool:
        return not self.problems and all(c.ok for c in self.counts)

    def count(self, name: str, expected: int, actual: int) -> None:
        self.counts.append(CountCheck(name, expected, actual))

    @property
    def failures(self) -> list[str]:
        """Every problem, count mismatches included, as text."""
        mismatches = [
            f"{c.name}: expected {c.expected}, found {c.actual}"
            for c in self.counts if not c.ok
        ]
        return mismatches + self.problems

    def summary(self) -> str:
        status = "OK" if self.ok else f"FAILED ({len(self.failures)} problems)"
        lines = [f"{self.dataset} at {self.root}: {status}, {len(self.counts)} counts checked"]
        lines += [f"  - {f}" for f in self.failures]
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "root": self.root,
            "ok": self.ok,
            "failures": self.failures,
            "notes": self.notes,
            "counts": [{**asdict(c), "ok": c.ok} for c in self.counts],
        }

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise IntegrityError(self.summary())


def _visible(paths: Iterable[Path]) -> list[Path]:
    return [p for p in paths if not p.name.startswith(".")]


def _files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in _visible(directory.iterdir()) if p.is_file())


def _subdirs(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in _visible(directory.iterdir()) if p.is_dir())


def _check_category_dirs(
    report: IntegrityReport, root: Path, official: tuple[str, ...],
    selected: tuple[str, ...], ignore: frozenset[str] = frozenset(),
) -> None:
    present = {p.name for p in _subdirs(root)} - ignore
    for cat in selected:
        if cat not in present:
            report.problems.append(f"category directory missing: {cat}")
    if set(selected) == set(official):
        extra = sorted(present - set(official))
        if extra:
            report.problems.append(f"unexpected directories at dataset root: {extra}")


def _image_size(path: Path) -> tuple[tuple[int, int], str]:
    """``((height, width), mode)`` from the header, without decoding pixels."""
    from PIL import Image

    with Image.open(path) as img:
        return (img.height, img.width), img.mode


# ---------------------------------------------------------------- MVTec AD

def check_mvtec(
    root: Path | str,
    *,
    expected: Mapping[str, MVTecCounts] = MVTEC_EXPECTED,
    categories: Iterable[str] | None = None,
    inspect_images: bool = False,
) -> IntegrityReport:
    """Check an MVTec AD copy against the documented counts.

    Args:
        root: The MVTec AD root (containing ``bottle/``, ``cable/`` ...).
        expected: Per-category counts; defaults to Table 1 of the paper.
        categories: Restrict to these; default all 15. The exact-category-set
            check only runs when all 15 are selected.
        inspect_images: Also read every image header to check side length,
            channel count and mask/image size agreement. Slower.
    """
    root = Path(root)
    report = IntegrityReport("mvtec_ad", str(root))
    if not root.is_dir():
        report.problems.append("dataset root is not a directory")
        return report

    selected = tuple(categories) if categories is not None else MVTEC_CATEGORIES
    unknown = [c for c in selected if c not in MVTEC_CATEGORIES]
    if unknown:
        raise ValueError(f"unknown MVTec AD categories: {unknown}")
    _check_category_dirs(report, root, MVTEC_CATEGORIES, selected)

    for cat in selected:
        cat_dir = root / cat
        if not cat_dir.is_dir():
            continue
        exp = expected[cat]
        train_dir, test_dir, gt_dir = cat_dir / "train", cat_dir / "test", cat_dir / "ground_truth"

        for d in _subdirs(train_dir):
            if d.name != "good":
                report.problems.append(
                    f"{cat}: train/{d.name} exists; MVTec AD trains on good images only"
                )
        train = _files(train_dir / "good")
        test_good = _files(test_dir / "good")
        defect_dirs = [d for d in _subdirs(test_dir) if d.name != "good"]
        defective = [f for d in defect_dirs for f in _files(d)]
        masks = [f for d in _subdirs(gt_dir) for f in _files(d)]

        report.count(f"{cat}/train/good", exp.train, len(train))
        report.count(f"{cat}/test/good", exp.test_good, len(test_good))
        report.count(f"{cat}/test/defective", exp.test_defective, len(defective))
        report.count(f"{cat}/ground_truth masks", exp.masks, len(masks))

        for f in train + test_good + defective:
            if f.suffix != ".png":
                report.problems.append(f"{cat}: non-.png image {f.relative_to(root).as_posix()}")
        for f in masks:
            if not f.name.endswith("_mask.png"):
                report.problems.append(
                    f"{cat}: unexpected file in ground_truth: {f.relative_to(root).as_posix()}"
                )
        if (gt_dir / "good").exists():
            report.problems.append(f"{cat}: ground_truth/good exists; normal images have no masks")

        expected_masks = {
            gt_dir / f.parent.name / f"{f.stem}_mask.png": f for f in defective
        }
        for mask_path, image in expected_masks.items():
            if not mask_path.is_file():
                report.problems.append(
                    f"{cat}: no mask for {image.relative_to(root).as_posix()}"
                )
        orphans = sorted(set(masks) - set(expected_masks))
        for m in orphans:
            report.problems.append(f"{cat}: mask without an image: {m.relative_to(root).as_posix()}")

        if inspect_images:
            _inspect_mvtec(report, root, cat, exp, train + test_good + defective, expected_masks)

    return report


def _inspect_mvtec(
    report: IntegrityReport, root: Path, cat: str, exp: MVTecCounts,
    images: list[Path], masks: Mapping[Path, Path],
) -> None:
    single, multi = 0, 0
    for f in images:
        size, mode = _image_size(f)
        if size != (exp.side_length, exp.side_length):
            report.problems.append(
                f"{cat}: {f.relative_to(root).as_posix()} is {size[1]}x{size[0]}, "
                f"expected {exp.side_length}x{exp.side_length}"
            )
        if mode in ("L", "I;16", "I", "1"):
            single += 1
        else:
            multi += 1
    if cat in MVTEC_GRAYSCALE and multi:
        report.notes.append(
            f"{cat}: {multi} image(s) are multi-channel although MVTec distributes "
            "this category as single-channel; the copy has been converted"
        )
    if cat not in MVTEC_GRAYSCALE and single:
        report.problems.append(f"{cat}: {single} unexpected single-channel image(s)")
    for mask_path, image in masks.items():
        if mask_path.is_file() and _image_size(mask_path)[0] != _image_size(image)[0]:
            report.problems.append(
                f"{cat}: mask {mask_path.relative_to(root).as_posix()} size differs from its image"
            )


# -------------------------------------------------------------------- VisA

def check_visa(
    root: Path | str,
    split_csv: Path | str = "split_csv/1cls.csv",
    *,
    expected: Mapping[str, VisACounts] = VISA_1CLS_EXPECTED,
    expected_sha256: str | None = VISA_1CLS_SHA256,
    categories: Iterable[str] | None = None,
    inspect_images: bool = False,
) -> IntegrityReport:
    """Check a VisA copy and its split file against the documented counts.

    Args:
        root: The VisA root (containing ``candle/`` ... and ``split_csv/``).
        split_csv: Split file; relative paths resolve against ``root``.
        expected: Per-category split counts; defaults to ``1cls.csv``.
        expected_sha256: Split file identity; ``None`` skips the hash check (the
            leakage check always runs).
        categories: Restrict to these; default all 12.
        inspect_images: Also check each mask has its image's dimensions.
    """
    root = Path(root)
    report = IntegrityReport("visa", str(root))
    if not root.is_dir():
        report.problems.append("dataset root is not a directory")
        return report

    selected = tuple(categories) if categories is not None else VISA_CATEGORIES
    unknown = [c for c in selected if c not in VISA_CATEGORIES]
    if unknown:
        raise ValueError(f"unknown VisA categories: {unknown}")
    _check_category_dirs(report, root, VISA_CATEGORIES, selected, ignore=frozenset({"split_csv"}))

    csv_path = Path(split_csv)
    csv_path = csv_path if csv_path.is_absolute() else root / csv_path
    rows: list[dict[str, str]] = []
    if not csv_path.is_file():
        report.problems.append(f"split file not found: {csv_path}")
    else:
        if expected_sha256 is not None:
            actual = sha256_file(csv_path)
            if actual != expected_sha256:
                report.problems.append(
                    f"split file SHA-256 {actual} differs from the official {expected_sha256}"
                )
        with open(csv_path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if tuple(reader.fieldnames or ()) != VISA_SPLIT_COLUMNS:
                report.problems.append(
                    f"split file columns {reader.fieldnames} != {list(VISA_SPLIT_COLUMNS)}"
                )
            else:
                rows = list(reader)
        try:
            check_split_rows(rows, str(csv_path))
        except SplitLeakageError as exc:
            report.problems.append(str(exc))

    for cat in selected:
        exp = expected[cat]
        cat_rows = [r for r in rows if r["object"] == cat]
        if rows:
            def n(split: str, label: str) -> int:
                return sum(r["split"] == split and r["label"] == label for r in cat_rows)

            report.count(f"{cat} split train/normal", exp.train_normal, n("train", "normal"))
            report.count(f"{cat} split test/normal", exp.test_normal, n("test", "normal"))
            report.count(f"{cat} split test/anomaly", exp.test_anomalous, n("test", "anomaly"))
            report.count(
                f"{cat} split masks", exp.masks,
                sum(bool(r["mask"].strip()) for r in cat_rows),
            )
            for r in cat_rows:
                for col in ("image", "mask"):
                    rel = r[col].strip()
                    if rel and not (root / rel).is_file():
                        report.problems.append(f"{cat}: {col} listed in split file not found: {rel}")
                if r["label"] == "anomaly" and not r["mask"].strip():
                    report.problems.append(f"{cat}: anomalous image {r['image']} has no mask")

        data = root / cat / "Data"
        normal = _files(data / "Images" / "Normal")
        anomaly = _files(data / "Images" / "Anomaly")
        masks = _files(data / "Masks" / "Anomaly")
        report.count(f"{cat} Images/Normal .JPG", exp.train_normal + exp.test_normal,
                     sum(f.suffix == ".JPG" for f in normal))
        report.count(f"{cat} Images/Anomaly .JPG", exp.test_anomalous,
                     sum(f.suffix == ".JPG" for f in anomaly))
        report.count(f"{cat} Masks/Anomaly .png", exp.masks, sum(f.suffix == ".png" for f in masks))
        for f in normal + anomaly:
            if f.suffix != ".JPG":
                report.problems.append(
                    f"{cat}: image {f.relative_to(root).as_posix()} is not uppercase .JPG; "
                    "the copy may have been re-encoded"
                )
        for f in masks:
            if f.suffix != ".png":
                report.problems.append(f"{cat}: mask {f.relative_to(root).as_posix()} is not .png")

        if inspect_images:
            for r in cat_rows:
                img, mask = root / r["image"], root / r["mask"].strip()
                if r["mask"].strip() and img.is_file() and mask.is_file():
                    if _image_size(img)[0] != _image_size(mask)[0]:
                        report.problems.append(f"{cat}: mask {r['mask']} size differs from its image")

    return report


# ---------------------------------------------------------- MVTec archive

def md5_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_mvtec_archive(
    path: Path | str,
    *,
    expected_md5: str | None = MVTEC_AD_ARCHIVE_MD5,
    expected_bytes: int | None = MVTEC_AD_ARCHIVE_BYTES,
) -> IntegrityReport:
    """Check ``mvtec_anomaly_detection.tar.xz`` by size and MD5.

    The expected MD5 is the download server's ETag, which that server was
    observed to set to the MD5 (``docs/datasets.md`` §1.6). A match is strong
    evidence of a byte-identical archive, but it is CDN behaviour, not a
    published checksum: the computed MD5 is recorded in the report's notes
    either way, so a reader can see what was actually compared.
    """
    path = Path(path)
    report = IntegrityReport("mvtec_ad_archive", str(path))
    if not path.is_file():
        report.problems.append("archive not found")
        return report
    size = path.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        report.problems.append(f"archive is {size} bytes, expected {expected_bytes}")
    md5 = md5_file(path)
    report.notes.append(f"computed MD5 {md5}; compared against ETag {expected_md5}")
    if expected_md5 is not None and md5 != expected_md5:
        report.problems.append(f"MD5 {md5} differs from the recorded ETag {expected_md5}")
    return report
