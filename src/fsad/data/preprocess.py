"""Image loading and preprocessing.

Three jobs:

1. **Load** an image as 3-channel RGB. MVTec AD ships *grid*, *screw* and
   *zipper* as single-channel images (``docs/datasets.md`` §1.1); both DINOv2
   and WideResNet-50 expect three channels, so a single channel is replicated.
   The decoder is a config field: ``pil`` (ours, the default in every config)
   or ``opencv``, AnomalyDINO's ``cv2.imread(path, IMREAD_COLOR)`` then BGR to
   RGB (``src/detection.py:89,150`` at dd35b0f). The second exists for the
   sanity check's controlled experiments (ADR-014, docs/sanity_check.md).
2. **Resize and normalise** for the backbone, driven entirely by config.
3. **Remember the native size**, so an anomaly map produced at network
   resolution can be mapped back to the ground-truth mask's resolution, which is
   where ADR-010 requires pixel metrics to be computed.

Preprocessing is deliberately *invertible*: a resize, with no crop. A centre
crop would discard the image border, and no map could then be restored to native
resolution without inventing values for the discarded band — the PatchCore
behaviour ADR-010 documents and declines to copy.

Config fields have no defaults in code. ``configs/data.yaml`` is the single
source of truth (rule 3 of ``CLAUDE.md``), and a test asserts the two agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np

__all__ = [
    "DECODERS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "PreprocessConfig",
    "PreprocessInfo",
    "PreprocessedImage",
    "load_mask",
    "load_rgb",
    "preprocess",
    "preprocess_rgb",
    "target_size",
    "to_native",
]

#: The standard ImageNet statistics, as used by torchvision, PatchCore and
#: AnomalyDINO.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

#: Image decoders :func:`load_rgb` offers.
DECODERS: tuple[str, ...] = ("pil", "opencv")

#: PIL modes that carry a single intensity channel.
_GRAYSCALE_MODES = frozenset({"1", "L", "LA", "I", "I;16", "F"})


@dataclass(frozen=True)
class PreprocessConfig:
    """Backbone input preparation. Every field is required; see module docstring."""

    resize_mode: Literal["smaller_edge", "square"]
    """``smaller_edge`` scales the shorter side to ``size`` and keeps the aspect
    ratio, as AnomalyDINO does (``src/backbones.py:109``). ``square`` scales both
    sides to ``size``."""
    size: int
    patch_multiple: int
    """Both output sides are rounded to a multiple of this. 14 for DINOv2's
    14-pixel patches; 1 to disable."""
    interpolation: Literal["bicubic", "bilinear"]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    decoder: Literal["pil", "opencv"]
    """How image files are decoded; see :func:`load_rgb`."""

    def __post_init__(self) -> None:
        if self.decoder not in DECODERS:
            raise ValueError(f"decoder must be one of {DECODERS}, got {self.decoder!r}")
        if self.resize_mode not in ("smaller_edge", "square"):
            raise ValueError(f"resize_mode must be smaller_edge or square, got {self.resize_mode!r}")
        if self.interpolation not in ("bicubic", "bilinear"):
            raise ValueError(f"interpolation must be bicubic or bilinear, got {self.interpolation!r}")
        if self.patch_multiple < 1:
            raise ValueError(f"patch_multiple must be >= 1, got {self.patch_multiple}")
        if self.size < self.patch_multiple or self.size % self.patch_multiple:
            raise ValueError(
                f"size={self.size} must be a positive multiple of "
                f"patch_multiple={self.patch_multiple}, so the shorter side lands "
                "exactly on the patch grid"
            )
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("mean and std must each have three entries")
        if any(s <= 0 for s in self.std):
            raise ValueError(f"std entries must be positive, got {self.std}")

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> "PreprocessConfig":
        return cls(
            resize_mode=cfg["resize_mode"],
            size=int(cfg["size"]),
            patch_multiple=int(cfg["patch_multiple"]),
            interpolation=cfg["interpolation"],
            mean=tuple(float(x) for x in cfg["mean"]),  # type: ignore[arg-type]
            std=tuple(float(x) for x in cfg["std"]),  # type: ignore[arg-type]
            decoder=cfg["decoder"],
        )

    @classmethod
    def from_yaml(cls, path: Path) -> "PreprocessConfig":
        import yaml

        with open(path) as fh:
            return cls.from_mapping(yaml.safe_load(fh)["preprocess"])


@dataclass(frozen=True)
class PreprocessInfo:
    """What is needed to map network-resolution output back to the image."""

    original_size: tuple[int, int]
    """Native ``(height, width)`` — the ground-truth mask's resolution."""
    resized_size: tuple[int, int]
    """``(height, width)`` fed to the backbone."""
    was_grayscale: bool
    """The source was single-channel and was replicated to three."""


@dataclass(frozen=True)
class PreprocessedImage:
    array: np.ndarray
    """Normalised float32, channels first: ``(3, height, width)``."""
    info: PreprocessInfo


def load_rgb(path: Path | str, *, decoder: str) -> tuple[np.ndarray, bool]:
    """Load an image as ``(height, width, 3)`` uint8 RGB.

    Returns ``(array, was_grayscale)``. A single-channel image is replicated into
    three identical channels, which is what PIL's ``convert("RGB")`` does for
    mode ``L``; this keeps the intensity unchanged rather than inventing colour.

    ``decoder``: ``pil`` decodes with PIL's ``convert("RGB")``; ``opencv`` with
    ``cv2.imread(path, cv2.IMREAD_COLOR)`` and ``COLOR_BGR2RGB``, as AnomalyDINO
    does. ``was_grayscale`` comes from the file's PIL mode either way (a header
    read). For 8-bit RGB and grayscale PNGs, such as MVTec AD's, the two give
    identical arrays (tested); for JPEGs they may differ slightly.
    """
    from PIL import Image

    if decoder not in DECODERS:
        raise ValueError(f"decoder must be one of {DECODERS}, got {decoder!r}")
    with Image.open(path) as img:
        was_grayscale = img.mode in _GRAYSCALE_MODES
        if decoder == "pil":
            rgb = img.convert("RGB")
            return np.asarray(rgb, dtype=np.uint8).copy(), was_grayscale
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"OpenCV could not decode {path}")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), was_grayscale


def load_mask(path: Path | str) -> np.ndarray:
    """Load a ground-truth mask as uint8 ``{0, 1}``; any non-zero is anomalous.

    Matches the official MVTec scorer and AnomalyDINO (``> 0``), so a copy that
    stores masks as ``{0, 1}`` rather than ``{0, 255}`` reads identically.
    """
    from PIL import Image

    with Image.open(path) as img:
        arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr.max(axis=2)
    return (arr > 0).astype(np.uint8)


def _round_to_multiple(value: float, multiple: int) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


def target_size(original: tuple[int, int], cfg: PreprocessConfig) -> tuple[int, int]:
    """The ``(height, width)`` an image of ``original`` size is resized to."""
    h, w = original
    if h < 1 or w < 1:
        raise ValueError(f"invalid image size {original}")
    if cfg.resize_mode == "square":
        return (cfg.size, cfg.size)
    scale = cfg.size / min(h, w)
    return (
        _round_to_multiple(h * scale, cfg.patch_multiple),
        _round_to_multiple(w * scale, cfg.patch_multiple),
    )


def preprocess(path: Path | str, cfg: PreprocessConfig) -> PreprocessedImage:
    """Load, convert to RGB, resize, and normalise one image."""
    rgb, was_grayscale = load_rgb(path, decoder=cfg.decoder)
    return preprocess_rgb(rgb, cfg, was_grayscale=was_grayscale)


def preprocess_rgb(
    rgb: np.ndarray, cfg: PreprocessConfig, *, was_grayscale: bool
) -> PreprocessedImage:
    """Resize and normalise an already-loaded ``(height, width, 3)`` uint8 image.

    Used directly for rotated support views (``fsad.features.augment``), which
    are made from the decoded image before resizing, as AnomalyDINO does.
    """
    from PIL import Image

    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) uint8, got {rgb.dtype} {rgb.shape}")
    original = (int(rgb.shape[0]), int(rgb.shape[1]))
    resized = target_size(original, cfg)

    resample = (
        Image.Resampling.BICUBIC if cfg.interpolation == "bicubic"
        else Image.Resampling.BILINEAR
    )
    # PIL takes (width, height). Its resize antialiases when downsampling, which
    # matches torchvision's Resize(antialias=True) on PIL input -- AnomalyDINO's
    # own transform.
    img = Image.fromarray(rgb).resize((resized[1], resized[0]), resample=resample)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(cfg.mean, np.float32)) / np.asarray(cfg.std, np.float32)
    arr = np.ascontiguousarray(arr.transpose(2, 0, 1))

    return PreprocessedImage(
        array=arr,
        info=PreprocessInfo(
            original_size=original, resized_size=resized, was_grayscale=was_grayscale
        ),
    )


def to_native(anomaly_map: np.ndarray, info: PreprocessInfo) -> np.ndarray:
    """Upsample an anomaly map to the image's native resolution (ADR-010).

    Delegates to :func:`fsad.eval.resolution.resize_anomaly_map`, so there is one
    implementation of map resizing in the project. Needed in particular for
    normal test images, which have no mask whose shape could supply the target.
    """
    from fsad.eval.resolution import resize_anomaly_map

    return resize_anomaly_map(anomaly_map, info.original_size)
