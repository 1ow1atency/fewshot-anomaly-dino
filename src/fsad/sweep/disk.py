"""Disk accounting for sweeps: estimated feature-cache size and usage logs.

The estimate is arithmetic, not a measurement. For every image a group of runs
will cache, it reads the image header (size only, no decoding), applies the
run's resize rule (:func:`fsad.data.preprocess.target_size`), and counts
``(H / stride) * (W / stride)`` grid cells, ``stride`` being the backbone's
(:func:`fsad.features.backbones.expected_patch_stride`), of its feature width at the
cache dtype. Rotated support views add, per group with rotation on, the number
of support images the pending runs could use at most (the sum of their ``k``,
capped by the pool) times the number of angles, at the largest grid of the
pool. Foreground masks and metadata are a few bytes per patch and are left out.

It is meant to be an upper bound for the features themselves: existing caches
on disk are not subtracted, and support images shared between runs are counted
once per run.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

from fsad.data.preprocess import target_size
from fsad.features.backbones import expected_feature_dim, expected_patch_stride
from fsad.features.cache import CACHE_DTYPES

__all__ = ["CacheEstimate", "dir_bytes", "disk_usage", "estimate_cache"]

GB = 1e9


def _patches(path: Path, prepared) -> int:
    """Feature-grid cells of one image: the resized size over the backbone's
    stride (not the preprocessing multiple, which may be larger)."""
    with Image.open(path) as im:
        w, h = im.size
    th, tw = target_size((h, w), prepared.preprocess_cfg)
    stride = expected_patch_stride(prepared.backbone, prepared.backbone_options)
    return (th // stride) * (tw // stride)


@dataclass
class CacheEstimate:
    per_category: dict[str, int] = field(default_factory=dict)
    """Estimated bytes per category (all its feature caches and views)."""

    @property
    def total_bytes(self) -> int:
        return sum(self.per_category.values())

    def peak_bytes(self, *, clear_category_cache: bool) -> int:
        """What must fit at once: one category if caches are cleared after each
        category, otherwise everything."""
        if not self.per_category:
            return 0
        return max(self.per_category.values()) if clear_category_cache else self.total_bytes

    def as_dict(self) -> dict:
        return {"per_category_gb": {c: round(b / GB, 3) for c, b in self.per_category.items()},
                "total_gb": round(self.total_bytes / GB, 3)}


def estimate_cache(groups: Iterable[Sequence]) -> CacheEstimate:
    """Estimate cache bytes for groups of prepared runs sharing a feature key.

    Each group is a non-empty sequence of :class:`fsad.pipeline.PreparedRun`
    with the same ``feature_key``.
    """
    est = CacheEstimate()
    for runs in groups:
        t = runs[0]
        itemsize = np.dtype(CACHE_DTYPES[t.cache_dtype]).itemsize
        per_patch = expected_feature_dim(t.backbone, t.backbone_options) * itemsize
        pool = list(t.reader.train_good(t.category))
        test = t.reader.samples(t.category, "test")
        pool_patches = [_patches(s.image_path, t) for s in pool]
        n = sum(pool_patches) + sum(_patches(s.image_path, t) for s in test)
        rotated = [r for r in runs if r.rotation.applied]
        if rotated:
            n_support = min(len(pool), sum(r.k for r in rotated))
            n_angles = max(len(r.angles) for r in rotated)
            n += n_support * n_angles * max(pool_patches)
        est.per_category[t.category] = est.per_category.get(t.category, 0) + n * per_patch
    return est


def _existing_ancestor(path: Path) -> Path:
    path = Path(path).resolve()
    while not path.exists():
        path = path.parent
    return path


def disk_usage(path: Path) -> dict[str, float]:
    """Total, used and free GB of the filesystem holding ``path``."""
    u = shutil.disk_usage(_existing_ancestor(path))
    return {"total_gb": round(u.total / GB, 3), "used_gb": round(u.used / GB, 3),
            "free_gb": round(u.free / GB, 3)}


def dir_bytes(path: Path) -> int:
    """Bytes of the regular files under ``path`` (0 if it does not exist)."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total
