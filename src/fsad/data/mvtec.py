"""MVTec AD reader.

Layout, from ``docs/datasets.md`` §1.4::

    <root>/<category>/train/good/000.png
    <root>/<category>/test/good/000.png
    <root>/<category>/test/<defect_type>/000.png
    <root>/<category>/ground_truth/<defect_type>/000_mask.png

``test/`` and ``ground_truth/`` and the ``_mask.png`` suffix are verified from
MVTec's official evaluation code. ``train/good/`` is the layout the literature
assumes but is not printed by any official source, so this reader checks it
strictly and fails loudly if a copy differs.

The reader is strict throughout. A training directory other than ``good``, or a
defective test image without its mask, raises :class:`DatasetLayoutError` rather
than being skipped: MVTec's training split is defect-free by construction, so
anything else there means a modified copy, and a missing mask means pixel
metrics would silently be computed over fewer regions.
"""

from __future__ import annotations

from pathlib import Path

from fsad.data.samples import (
    ANOMALOUS,
    NORMAL,
    DatasetLayoutError,
    Sample,
    dataset_root,
)

__all__ = [
    "MVTEC_CATEGORIES",
    "MVTEC_GRAYSCALE",
    "MVTEC_OBJECTS",
    "MVTEC_TEXTURES",
    "MVTecAD",
]

#: Exactly the ``OBJECT_NAMES`` list in MVTec's official evaluation code
#: (``generic_util.py``). ``docs/datasets.md`` §1.3.
MVTEC_CATEGORIES: tuple[str, ...] = (
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
)

#: The five texture categories (CVPR 2019 paper, Table 1).
MVTEC_TEXTURES: tuple[str, ...] = ("carpet", "grid", "leather", "tile", "wood")

MVTEC_OBJECTS: tuple[str, ...] = tuple(
    c for c in MVTEC_CATEGORIES if c not in MVTEC_TEXTURES
)

#: Distributed as single-channel images (CVPR 2019 paper, §4, p. 5). Converted to
#: three channels at load time by :mod:`fsad.data.preprocess`.
MVTEC_GRAYSCALE: tuple[str, ...] = ("grid", "screw", "zipper")

_IMAGE_SUFFIXES = frozenset({".png"})
_GOOD = "good"


def _list_images(directory: Path) -> list[Path]:
    """Image files in ``directory``, sorted by name for a stable order."""
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES
    )


class MVTecAD:
    """Lists MVTec AD samples. Never decodes an image."""

    name = "mvtec_ad"

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise DatasetLayoutError(f"MVTec AD root {self.root} is not a directory")

    @classmethod
    def from_data_root(
        cls, subdir: str, data_root: Path | None = None
    ) -> "MVTecAD":
        """Construct from ``<DATA_ROOT>/<subdir>``; ``subdir`` comes from config."""
        return cls(dataset_root(subdir, data_root))

    @property
    def categories(self) -> tuple[str, ...]:
        return MVTEC_CATEGORIES

    def _category_dir(self, category: str) -> Path:
        if category not in MVTEC_CATEGORIES:
            raise ValueError(
                f"unknown MVTec AD category {category!r}; expected one of "
                f"{', '.join(MVTEC_CATEGORIES)}"
            )
        path = self.root / category
        if not path.is_dir():
            raise DatasetLayoutError(f"category directory missing: {path}")
        return path

    def _sample(
        self,
        image: Path,
        *,
        label: int,
        mask: Path | None,
        category: str,
        defect_type: str,
        split: str,
    ) -> Sample:
        return Sample(
            image_path=image.resolve(),
            label=label,
            mask_path=mask.resolve() if mask is not None else None,
            category=category,
            defect_type=defect_type,
            split=split,
            relpath=image.relative_to(self.root).as_posix(),
        )

    def train_samples(self, category: str) -> list[Sample]:
        """``train/good`` — the only training data MVTec AD ships."""
        cat_dir = self._category_dir(category)
        train_dir = cat_dir / "train"
        if not train_dir.is_dir():
            raise DatasetLayoutError(f"missing training directory: {train_dir}")

        subdirs = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
        unexpected = [d for d in subdirs if d != _GOOD]
        if unexpected:
            raise DatasetLayoutError(
                f"{train_dir} contains {unexpected}; MVTec AD's training split is "
                "defect-free and holds only 'good'. Anything else means a modified "
                "copy, and possibly anomalous images where support sets are drawn."
            )
        good_dir = train_dir / _GOOD
        if not good_dir.is_dir():
            raise DatasetLayoutError(f"missing {good_dir}")

        images = _list_images(good_dir)
        if not images:
            raise DatasetLayoutError(f"no images in {good_dir}")
        return [
            self._sample(
                p, label=NORMAL, mask=None, category=category,
                defect_type=_GOOD, split="train",
            )
            for p in images
        ]

    def test_samples(self, category: str) -> list[Sample]:
        """``test/<defect_type>``, with masks from ``ground_truth/``."""
        cat_dir = self._category_dir(category)
        test_dir = cat_dir / "test"
        gt_dir = cat_dir / "ground_truth"
        if not test_dir.is_dir():
            raise DatasetLayoutError(f"missing test directory: {test_dir}")

        samples: list[Sample] = []
        for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            defect = defect_dir.name
            for image in _list_images(defect_dir):
                if defect == _GOOD:
                    samples.append(self._sample(
                        image, label=NORMAL, mask=None, category=category,
                        defect_type=_GOOD, split="test",
                    ))
                    continue
                # Official convention: <gt>/<defect>/<stem>_mask.png.
                mask = gt_dir / defect / f"{image.stem}_mask.png"
                if not mask.is_file():
                    raise DatasetLayoutError(
                        f"defective test image {image} has no mask at {mask}. "
                        "Every anomalous MVTec AD test image ships with one; a "
                        "missing mask would drop that defect from pixel metrics."
                    )
                samples.append(self._sample(
                    image, label=ANOMALOUS, mask=mask, category=category,
                    defect_type=defect, split="test",
                ))
        if not samples:
            raise DatasetLayoutError(f"no test images under {test_dir}")
        return samples

    def samples(self, category: str, split: str | None = None) -> list[Sample]:
        """All samples for a category, or only ``"train"`` / ``"test"``."""
        if split == "train":
            return self.train_samples(category)
        if split == "test":
            return self.test_samples(category)
        if split is None:
            return self.train_samples(category) + self.test_samples(category)
        raise ValueError(f"split must be 'train', 'test' or None, got {split!r}")

    def train_good(self, category: str) -> list[Sample]:
        """The support pool: normal training images only."""
        return self.train_samples(category)
