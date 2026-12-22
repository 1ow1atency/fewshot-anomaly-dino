"""Expected per-category counts, transcribed from ``docs/datasets.md``.

Every number here is copied from a table in that document, which records its
official source; ``tests/test_integrity.py`` parses those tables and fails if
the two ever disagree, so this module cannot drift from the documented values.

- MVTec AD: Table 1 of the CVPR 2019 paper (``docs/datasets.md`` §1.2), plus
  the side lengths from the same table.
- VisA: the ``1cls.csv`` assignment, computed from the official split file
  (``docs/datasets.md`` §2.5).
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "MVTEC_AD_ARCHIVE_BYTES",
    "MVTEC_AD_ARCHIVE_MD5",
    "MVTEC_EXPECTED",
    "MVTecCounts",
    "VISA_1CLS_EXPECTED",
    "VisACounts",
]


@dataclass(frozen=True)
class MVTecCounts:
    train: int
    test_good: int
    test_defective: int
    side_length: int

    @property
    def masks(self) -> int:
        """One mask per defective test image, none for ``test/good``."""
        return self.test_defective


@dataclass(frozen=True)
class VisACounts:
    train_normal: int
    test_normal: int
    test_anomalous: int

    @property
    def masks(self) -> int:
        return self.test_anomalous


# docs/datasets.md §1.2 -- (train, test good, test defective, side length).
MVTEC_EXPECTED: dict[str, MVTecCounts] = {
    "carpet": MVTecCounts(280, 28, 89, 1024),
    "grid": MVTecCounts(264, 21, 57, 1024),
    "leather": MVTecCounts(245, 32, 92, 1024),
    "tile": MVTecCounts(230, 33, 84, 840),
    "wood": MVTecCounts(247, 19, 60, 1024),
    "bottle": MVTecCounts(209, 20, 63, 900),
    "cable": MVTecCounts(224, 58, 92, 1024),
    "capsule": MVTecCounts(219, 23, 109, 1000),
    "hazelnut": MVTecCounts(391, 40, 70, 1024),
    "metal_nut": MVTecCounts(220, 22, 93, 700),
    "pill": MVTecCounts(267, 26, 141, 800),
    "screw": MVTecCounts(320, 41, 119, 1024),
    "toothbrush": MVTecCounts(60, 12, 30, 1024),
    "transistor": MVTecCounts(213, 60, 40, 1024),
    "zipper": MVTecCounts(240, 32, 119, 1024),
}

# docs/datasets.md §2.5 -- (train normal, test normal, test anomalous).
VISA_1CLS_EXPECTED: dict[str, VisACounts] = {
    "candle": VisACounts(900, 100, 100),
    "capsules": VisACounts(542, 60, 100),
    "cashew": VisACounts(450, 50, 100),
    "chewinggum": VisACounts(453, 50, 100),
    "fryum": VisACounts(450, 50, 100),
    "macaroni1": VisACounts(900, 100, 100),
    "macaroni2": VisACounts(900, 100, 100),
    "pcb1": VisACounts(904, 100, 100),
    "pcb2": VisACounts(901, 100, 100),
    "pcb3": VisACounts(905, 101, 100),
    "pcb4": VisACounts(904, 101, 100),
    "pipe_fryum": VisACounts(450, 50, 100),
}

#: The archive's ETag on MVTec's download server (docs/datasets.md §1.6). The
#: server was observed to serve ETag = MD5 for single-part objects, so this is a
#: strong hint of a byte-identical archive -- **not** an official checksum. Re-read
#: the live ETag at download time; it changes if MVTec re-uploads.
MVTEC_AD_ARCHIVE_MD5 = "eefca59f2cede9c3fc5b6befbfec275e"
MVTEC_AD_ARCHIVE_BYTES = 5_264_982_680
