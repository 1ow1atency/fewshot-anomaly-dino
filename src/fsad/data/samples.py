"""The sample record every reader returns, the errors they raise, and how a
dataset root is located.

Readers return *paths*, not pixels. Loading and preprocessing are separate
(:mod:`fsad.data.preprocess`), so that listing a dataset, sampling a support set
and checking integrity never decode an image.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ANOMALOUS",
    "DATA_ROOT_ENV",
    "NORMAL",
    "DataError",
    "DataRootError",
    "DatasetLayoutError",
    "Sample",
    "SplitLeakageError",
    "data_root",
    "dataset_root",
]

NORMAL = 0
ANOMALOUS = 1

DATA_ROOT_ENV = "DATA_ROOT"


class DataError(Exception):
    """Base class for dataset problems."""


class DataRootError(DataError):
    """``DATA_ROOT`` is unset or does not point at a directory."""


class DatasetLayoutError(DataError):
    """The files on disk do not have the structure the dataset is distributed
    with: a missing directory, a missing mask, an unexpected split."""


class SplitLeakageError(DataError):
    """A split would put anomalous images into the training data.

    Few-shot support images must come only from normal training data (rule 2 of
    ``CLAUDE.md``, ``docs/research_plan.md`` §2.1). A split file that labels an
    anomalous image as ``train`` is refused outright — not filtered, refused —
    because silently dropping the offending rows would hide that the wrong file
    was supplied. ``docs/datasets.md`` §2.5 records the concrete case: VisA's
    ``2cls_fewshot.csv`` puts 240 anomalous images in ``train`` despite its name.
    """


@dataclass(frozen=True)
class Sample:
    """One image, as a reader lists it."""

    image_path: Path
    """Absolute path to the image."""
    label: int
    """``NORMAL`` (0) or ``ANOMALOUS`` (1)."""
    mask_path: Path | None
    """Absolute path to the ground-truth mask; ``None`` for normal images."""
    category: str
    """Category directory name, exactly as distributed (e.g. ``metal_nut``)."""
    defect_type: str
    """``"good"`` for normal images. For MVTec AD, the defect directory name. For
    VisA, ``"anomaly"``: its split files carry no per-image defect class."""
    split: str
    """``"train"`` or ``"test"``."""
    relpath: str
    """Image path relative to the dataset root, POSIX-style. This, not the
    absolute path, is what manifests record, so they are portable between
    machines."""

    @property
    def is_normal(self) -> bool:
        return self.label == NORMAL

    @property
    def is_train_good(self) -> bool:
        """The only kind of sample a support set may contain."""
        return self.split == "train" and self.label == NORMAL


def data_root() -> Path:
    """The directory named by ``DATA_ROOT``.

    There is no default and no fallback (rule 5 of ``CLAUDE.md``): an unset
    variable is an error that names the variable, rather than a guess that might
    read the wrong data or write into the repository.
    """
    value = os.environ.get(DATA_ROOT_ENV, "").strip()
    if not value:
        raise DataRootError(
            f"{DATA_ROOT_ENV} is not set. Point it at the directory holding the "
            f"datasets, e.g. `export {DATA_ROOT_ENV}=/path/to/datasets`."
        )
    root = Path(value).expanduser()
    if not root.is_dir():
        raise DataRootError(f"{DATA_ROOT_ENV}={value!r} is not a directory")
    return root


def dataset_root(subdir: str, root: Path | None = None) -> Path:
    """``<DATA_ROOT>/<subdir>``, verified to exist."""
    base = root if root is not None else data_root()
    path = Path(base) / subdir
    if not path.is_dir():
        raise DataRootError(
            f"expected the dataset at {path}, but that is not a directory. "
            f"Check {DATA_ROOT_ENV} and the subdirectory name in configs/data.yaml."
        )
    return path
