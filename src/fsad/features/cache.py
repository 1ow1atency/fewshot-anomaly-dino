"""Per-category feature cache: extract once, reuse across every support draw.

``docs/research_plan.md`` §5.4: features are extracted once per (image,
backbone, resolution), cached in fp16 per category, and every cache records
what produced it "so a stale cache cannot silently contaminate a run".

Layout of one cache entry, a directory::

    <cache_root>/<dataset>/<category>/<backbone>_<size>_<fingerprint[:16]>/
        features.npy    (total_patches, D) float16, all images concatenated
        fg_mask.npy     (total_patches,) bool; DINOv2 only (AnomalyDINO masking)
        index.json      per image: relpath, offset, grid, original/resized size
        metadata.json   fingerprint inputs + provenance (see below)

**Fingerprint.** SHA-256 over everything that determines the numbers: backbone
name and options, the weights' SHA-256, the preprocessing config, the masking
config, the cache schema version, and a hash of the *source code* of the
extraction path (:data:`EXTRACTION_SOURCES`). A change to any of them selects a
different directory. A run never reads features computed differently from what
it asked for.

**Validation on load.** The directory's ``metadata.json`` must carry the same
fingerprint and the same image-list hash (sorted relative paths). A mismatch
raises :class:`StaleCacheError`. Deleting is left to a person.

**Provenance.** ``metadata.json`` records the commit, ``git_dirty`` and
``exploratory`` of the run that built it. A non-exploratory run refuses a cache
built by an exploratory one (ADR-012). It may use a clean cache built at a
different commit, because the fingerprint pins the extraction code itself; the
results file records the cache's commit alongside its own.

**Precision.** Features are float32 when extracted and float16 on disk, as the
plan specifies. The masks are computed from the float32 features *before* the
cast, so float16 rounding cannot flip a patch across the masking threshold.
Distances are computed after upcasting back to float32.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from fsad.data.preprocess import PreprocessConfig, preprocess
from fsad.data.samples import Sample
from fsad.features.backbones import FeatureExtractor
from fsad.features.masking import MaskingConfig, dinov2_foreground_mask
from fsad.utils.provenance import repo_root, sha256_file, sha256_text, utc_now_iso

__all__ = [
    "CACHE_SCHEMA_VERSION",
    "EXTRACTION_SOURCES",
    "CacheProvenanceError",
    "FeatureCache",
    "ImageFeatures",
    "StaleCacheError",
    "build_or_load",
    "cache_fingerprint",
    "extraction_code_sha256",
]

CACHE_SCHEMA_VERSION = 1

#: Source files whose contents determine extracted features, relative to the
#: repository root. Their combined hash is part of the fingerprint.
EXTRACTION_SOURCES: tuple[str, ...] = (
    "src/fsad/data/preprocess.py",
    "src/fsad/features/backbones.py",
    "src/fsad/features/patchcore.py",
    "src/fsad/features/masking.py",
    "src/fsad/features/cache.py",
)


class StaleCacheError(RuntimeError):
    """A cache directory exists but does not match what was requested."""


class CacheProvenanceError(RuntimeError):
    """A non-exploratory run was offered a cache built by an exploratory one."""


def extraction_code_sha256() -> str:
    root = repo_root()
    parts = [f"{rel}:{sha256_file(root / rel)}" for rel in EXTRACTION_SOURCES]
    return sha256_text("\n".join(parts))


def cache_fingerprint(
    extractor: FeatureExtractor,
    preprocess_cfg: PreprocessConfig,
    masking_cfg: MaskingConfig | None,
) -> tuple[str, dict[str, Any]]:
    """``(fingerprint, inputs)``: the inputs are written into the metadata."""
    inputs = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "backbone": extractor.describe(),
        "preprocess": {
            "resize_mode": preprocess_cfg.resize_mode,
            "size": preprocess_cfg.size,
            "patch_multiple": preprocess_cfg.patch_multiple,
            "interpolation": preprocess_cfg.interpolation,
            "mean": list(preprocess_cfg.mean),
            "std": list(preprocess_cfg.std),
        },
        "masking": None if masking_cfg is None else {
            "threshold": masking_cfg.threshold,
            "kernel_size": masking_cfg.kernel_size,
            "border": masking_cfg.border,
            "center_keep_fraction": masking_cfg.center_keep_fraction,
        },
        "extraction_code_sha256": extraction_code_sha256(),
    }
    return sha256_text(json.dumps(inputs, sort_keys=True)), inputs


def _image_list_sha256(relpaths: Sequence[str]) -> str:
    return sha256_text("\n".join(sorted(relpaths)))


@dataclass(frozen=True)
class ImageFeatures:
    features: torch.Tensor
    """``(h * w, D)`` float32."""
    grid: tuple[int, int]
    fg_mask: np.ndarray | None
    """``(h * w,)`` bool, or ``None`` for backbones without masking."""
    original_size: tuple[int, int]
    resized_size: tuple[int, int]


class FeatureCache:
    """A loaded cache entry. Features are memory-mapped, not read eagerly."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.metadata: dict[str, Any] = json.loads((directory / "metadata.json").read_text())
        index = json.loads((directory / "index.json").read_text())
        self._index: dict[str, dict[str, Any]] = {e["relpath"]: e for e in index}
        self._features = np.load(directory / "features.npy", mmap_mode="r")
        mask_path = directory / "fg_mask.npy"
        self._mask = np.load(mask_path) if mask_path.exists() else None

    @property
    def relpaths(self) -> list[str]:
        return list(self._index)

    def __contains__(self, relpath: str) -> bool:
        return relpath in self._index

    def get(self, relpath: str) -> ImageFeatures:
        e = self._index[relpath]
        lo, hi = e["offset"], e["offset"] + e["grid"][0] * e["grid"][1]
        return ImageFeatures(
            features=torch.from_numpy(np.asarray(self._features[lo:hi], dtype=np.float32)),
            grid=(e["grid"][0], e["grid"][1]),
            fg_mask=None if self._mask is None else self._mask[lo:hi].copy(),
            original_size=tuple(e["original_size"]),
            resized_size=tuple(e["resized_size"]),
        )


def _extract_all(
    samples: Sequence[Sample],
    extractor: FeatureExtractor,
    preprocess_cfg: PreprocessConfig,
    masking_cfg: MaskingConfig | None,
    device: torch.device,
    on_image: Callable[[int, int], None] | None,
) -> tuple[np.ndarray, np.ndarray | None, list[dict[str, Any]]]:
    chunks: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    index: list[dict[str, Any]] = []
    offset = 0
    for n, s in enumerate(samples):
        img = preprocess(s.image_path, preprocess_cfg)
        x = torch.from_numpy(img.array).unsqueeze(0).to(device)
        grid_feats = extractor(x)[0].cpu()                      # (h, w, D) float32
        h, w, d = grid_feats.shape
        flat = grid_feats.reshape(h * w, d).numpy()
        if masking_cfg is not None:
            masks.append(dinov2_foreground_mask(flat, (h, w), masking_cfg))
        half = flat.astype(np.float16)
        if not np.isfinite(half).all():
            raise ValueError(f"float16 overflow caching features of {s.relpath}")
        chunks.append(half)
        index.append({
            "relpath": s.relpath, "offset": offset, "grid": [h, w],
            "original_size": list(img.info.original_size),
            "resized_size": list(img.info.resized_size),
            "was_grayscale": img.info.was_grayscale,
        })
        offset += h * w
        if on_image is not None:
            on_image(n + 1, len(samples))
    feats = np.concatenate(chunks, axis=0)
    return feats, (np.concatenate(masks) if masking_cfg is not None else None), index


def build_or_load(
    samples: Sequence[Sample],
    extractor: FeatureExtractor,
    preprocess_cfg: PreprocessConfig,
    *,
    cache_root: Path,
    dataset: str,
    category: str,
    masking_cfg: MaskingConfig | None,
    provenance: Mapping[str, Any],
    device: torch.device | str = "cpu",
    on_image: Callable[[int, int], None] | None = None,
) -> tuple[FeatureCache, bool]:
    """Load the matching cache, or extract and write it. Returns ``(cache, built)``.

    Args:
        samples: Every image of the category that a run will touch (support pool
            and test set), so one cache serves all draws.
        masking_cfg: Required for backbones that support masking (the masks are
            cached so masking can be switched on per run); must be ``None``
            otherwise.
        provenance: The building run's ``run_provenance`` dict.
    """
    if extractor.supports_masking and masking_cfg is None:
        raise ValueError(f"{extractor.name} caches foreground masks; masking_cfg is required")
    if not extractor.supports_masking and masking_cfg is not None:
        raise ValueError(f"{extractor.name} does not support masking")
    if preprocess_cfg.patch_multiple % extractor.patch_multiple:
        raise ValueError(
            f"preprocess patch_multiple {preprocess_cfg.patch_multiple} is not a multiple "
            f"of {extractor.name}'s {extractor.patch_multiple}"
        )
    relpaths = [s.relpath for s in samples]
    if len(set(relpaths)) != len(relpaths):
        raise ValueError("duplicate images in the cache request")

    fingerprint, inputs = cache_fingerprint(extractor, preprocess_cfg, masking_cfg)
    images_sha = _image_list_sha256(relpaths)
    directory = (Path(cache_root) / dataset / category
                 / f"{extractor.name}_{preprocess_cfg.size}_{fingerprint[:16]}")

    if directory.exists():
        cache = FeatureCache(directory)
        meta = cache.metadata
        if meta.get("fingerprint") != fingerprint:
            raise StaleCacheError(f"{directory} has fingerprint {meta.get('fingerprint')}, expected {fingerprint}")
        if meta.get("image_list_sha256") != images_sha:
            raise StaleCacheError(
                f"{directory} was built for a different image list ({meta.get('n_images')} images); "
                "the dataset copy changed. Delete the directory to rebuild."
            )
        if meta.get("exploratory") is not False and not provenance["exploratory"]:
            raise CacheProvenanceError(
                f"{directory} was built by an exploratory or dirty-tree run and cannot "
                "feed a non-exploratory run (ADR-012). Delete it to rebuild cleanly."
            )
        return cache, False

    feats, masks, index = _extract_all(samples, extractor, preprocess_cfg, masking_cfg,
                                       torch.device(device), on_image)
    metadata = {
        "fingerprint": fingerprint,
        "fingerprint_inputs": inputs,
        "dataset": dataset,
        "category": category,
        "n_images": len(samples),
        "n_patches": int(feats.shape[0]),
        "feature_dim": int(feats.shape[1]),
        "dtype": "float16",
        "image_list_sha256": images_sha,
        "git_commit": provenance["git_commit"],
        "git_dirty": provenance["git_dirty"],
        "exploratory": provenance["exploratory"],
        "torch_version": torch.__version__,
        "created_utc": utc_now_iso(),
    }
    directory.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=directory.parent, prefix=".tmp_"))
    try:
        np.save(tmp / "features.npy", feats)
        if masks is not None:
            np.save(tmp / "fg_mask.npy", masks)
        (tmp / "index.json").write_text(json.dumps(index))
        (tmp / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, directory)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return FeatureCache(directory), True
