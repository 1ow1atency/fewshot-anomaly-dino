"""VisA reader, driven by the official split CSV.

The raw archive has no train/test split on disk (``docs/datasets.md`` §2.4)::

    <root>/<category>/Data/Images/Normal/0000.JPG
    <root>/<category>/Data/Images/Anomaly/000.JPG
    <root>/<category>/Data/Masks/Anomaly/000.png

The split exists only in ``split_csv/*.csv``, whose columns are
``object,split,label,image,mask`` with paths relative to the dataset root. This
reader uses ``1cls.csv``, the standard few-shot split and the only official one
whose training partition is entirely normal.

Two independent guards protect the training data:

1. **Content.** Any row with ``split == train`` and ``label == anomaly`` raises
   :class:`SplitLeakageError`, whatever the file is called. This is the guard
   that matters, because it catches the real hazard — ``2cls_fewshot.csv`` puts
   240 anomalous images into ``train`` despite its name — even if the file has
   been renamed to ``1cls.csv``.
2. **Identity.** Optionally, the file's SHA-256 is checked against the official
   ``1cls.csv``. A mismatch means the test set itself may differ from the one
   the literature reports on.
"""

from __future__ import annotations

import csv
from pathlib import Path

from fsad.data.samples import (
    ANOMALOUS,
    NORMAL,
    DatasetLayoutError,
    Sample,
    SplitLeakageError,
    dataset_root,
)
from fsad.utils.provenance import sha256_file

__all__ = [
    "VISA_1CLS_SHA256",
    "VISA_CATEGORIES",
    "VISA_SPLIT_COLUMNS",
    "VisA",
    "check_split_rows",
]

#: Directory names, from the ``object`` column of the official CSVs — not the
#: README's display names, which differ ("Candles", "Macaronis1", "Chewing gum").
#: ``docs/datasets.md`` §2.3.
VISA_CATEGORIES: tuple[str, ...] = (
    "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
    "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
)

VISA_SPLIT_COLUMNS: tuple[str, ...] = ("object", "split", "label", "image", "mask")

#: SHA-256 of the official ``split_csv/1cls.csv`` from amazon-science/spot-diff,
#: 660,329 bytes, measured 2026-12-22 and re-confirmed against the live file.
VISA_1CLS_SHA256 = "a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995"

_SPLITS = frozenset({"train", "test"})
_LABELS = {"normal": NORMAL, "anomaly": ANOMALOUS}


def check_split_rows(rows: list[dict[str, str]], source: str) -> None:
    """Refuse any split that puts an anomalous image in ``train``.

    Separated out so the integrity checker applies exactly the same rule.
    """
    leaked = [
        r["image"] for r in rows
        if r.get("split") == "train" and r.get("label") == "anomaly"
    ]
    if leaked:
        examples = ", ".join(leaked[:3])
        raise SplitLeakageError(
            f"{source} assigns {len(leaked)} anomalous image(s) to train (e.g. "
            f"{examples}). Support sets must come from normal training data only "
            "(CLAUDE.md rule 2). This is what VisA's 2cls_fewshot.csv does despite "
            "its name; use split_csv/1cls.csv. See docs/datasets.md section 2.5."
        )


def _read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != VISA_SPLIT_COLUMNS:
            raise DatasetLayoutError(
                f"{path} has columns {reader.fieldnames}; the official VisA split "
                f"files have exactly {list(VISA_SPLIT_COLUMNS)}"
            )
        return list(reader)


class VisA:
    """Lists VisA samples from a split CSV. Never decodes an image."""

    name = "visa"

    def __init__(
        self,
        root: Path | str,
        split_csv: Path | str,
        *,
        expected_sha256: str | None = VISA_1CLS_SHA256,
    ) -> None:
        """
        Args:
            root: The VisA root, containing one directory per category.
            split_csv: The split file. Relative paths resolve against ``root``.
            expected_sha256: Verify the split file's identity. Defaults to the
                official ``1cls.csv``. Pass ``None`` only for a deliberately
                custom split; the leakage check runs regardless.
        """
        self.root = Path(root)
        if not self.root.is_dir():
            raise DatasetLayoutError(f"VisA root {self.root} is not a directory")
        split_path = Path(split_csv)
        self.split_csv = split_path if split_path.is_absolute() else self.root / split_path
        if not self.split_csv.is_file():
            raise DatasetLayoutError(
                f"VisA split file not found: {self.split_csv}. The S3 archive may "
                "not include split_csv/; the official file is at "
                "https://github.com/amazon-science/spot-diff/tree/main/split_csv"
            )

        if expected_sha256 is not None:
            actual = sha256_file(self.split_csv)
            if actual != expected_sha256:
                raise DatasetLayoutError(
                    f"{self.split_csv} has SHA-256 {actual}, not the expected "
                    f"{expected_sha256}. A different split file means a different "
                    "test set. Use the official split_csv/1cls.csv, or pass "
                    "expected_sha256=None for a deliberately custom split."
                )

        rows = _read_rows(self.split_csv)
        # The leakage guard runs before anything is returned, unconditionally.
        check_split_rows(rows, str(self.split_csv))
        self._samples = self._build(rows)

    @classmethod
    def from_data_root(
        cls,
        subdir: str,
        split_csv: str,
        *,
        expected_sha256: str | None = VISA_1CLS_SHA256,
        data_root: Path | None = None,
    ) -> "VisA":
        return cls(
            dataset_root(subdir, data_root), split_csv, expected_sha256=expected_sha256
        )

    def _build(self, rows: list[dict[str, str]]) -> dict[str, list[Sample]]:
        by_category: dict[str, list[Sample]] = {}
        for line, row in enumerate(rows, start=2):  # line 1 is the header
            where = f"{self.split_csv}:{line}"
            category = row["object"]
            if category not in VISA_CATEGORIES:
                raise DatasetLayoutError(f"{where}: unknown VisA category {category!r}")
            split = row["split"]
            if split not in _SPLITS:
                raise DatasetLayoutError(f"{where}: unknown split {split!r}")
            if row["label"] not in _LABELS:
                raise DatasetLayoutError(f"{where}: unknown label {row['label']!r}")
            label = _LABELS[row["label"]]

            image = self.root / row["image"]
            if not image.is_file():
                raise DatasetLayoutError(f"{where}: image not found: {image}")

            mask: Path | None = None
            if label == ANOMALOUS:
                if not row["mask"].strip():
                    raise DatasetLayoutError(
                        f"{where}: anomalous image {row['image']} has no mask"
                    )
                mask = self.root / row["mask"]
                if not mask.is_file():
                    raise DatasetLayoutError(f"{where}: mask not found: {mask}")

            by_category.setdefault(category, []).append(Sample(
                image_path=image.resolve(),
                label=label,
                mask_path=mask.resolve() if mask is not None else None,
                category=category,
                defect_type="good" if label == NORMAL else "anomaly",
                split=split,
                relpath=Path(row["image"]).as_posix(),
            ))

        for category in by_category:
            by_category[category].sort(key=lambda s: (s.split, s.relpath))
        return by_category

    @property
    def categories(self) -> tuple[str, ...]:
        """Categories present in the split file, in canonical order."""
        return tuple(c for c in VISA_CATEGORIES if c in self._samples)

    def samples(self, category: str, split: str | None = None) -> list[Sample]:
        if category not in VISA_CATEGORIES:
            raise ValueError(
                f"unknown VisA category {category!r}; expected one of "
                f"{', '.join(VISA_CATEGORIES)}"
            )
        if category not in self._samples:
            raise DatasetLayoutError(f"{self.split_csv} has no rows for {category!r}")
        if split not in (None, "train", "test"):
            raise ValueError(f"split must be 'train', 'test' or None, got {split!r}")
        rows = self._samples[category]
        return list(rows) if split is None else [s for s in rows if s.split == split]

    def train_good(self, category: str) -> list[Sample]:
        """The support pool: normal training images only."""
        return [s for s in self.samples(category, "train") if s.label == NORMAL]
