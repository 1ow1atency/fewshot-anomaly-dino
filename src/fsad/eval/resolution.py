"""The resolution at which pixel-level metrics are computed.

Pixel AUROC and AUPRO compare an anomaly map against a ground-truth mask, and
the two are rarely the same size: a patch-based scorer produces a map at the
feature grid's resolution (for DINOv2 ViT-S/14 at 448 input, a 32x32 grid),
while MVTec AD masks are 700x700 to 1024x1024. Something has to be resized, and
*which* thing is resized changes the numbers.

This module owns that choice. The default is ``"native"``: the anomaly map is
upsampled to the ground-truth mask and the mask is never touched. See
``docs/decisions.md`` ADR-010 for why, and ``configs/eval.yaml`` for the config
key that selects it.

The short version of ADR-010:

* MVTec's official scorer *requires* maps at the dataset's own resolution, so
  ``"native"`` is the only setting whose numbers are directly checkable against
  it.
* Downsampling a mask destroys small regions, and AUPRO counts regions. A
  4-pixel defect in a 1024x1024 mask can vanish entirely at 256x256, silently
  removing it from the denominator — which flatters exactly the detector AUPRO
  exists to penalise.
* **AnomalyDINO's own code already evaluates at native resolution**, so this is
  the convention of the method this project builds on, not a departure from it.
* PatchCore's code does something different — resize to 256, centre-crop to 224,
  masks included — which is available here as ``"patchcore_224"`` for baseline
  sanity checks only, never for a headline number.

Three settings:

``"native"``
    Default and the only setting used for reported results. Upsamples each map to
    its mask; never touches a mask.
``"patchcore_224"``
    The literature convention, reproducing PatchCore's repository exactly. For
    checking a baseline against published numbers, always labelled as such.
``<int>``
    Resize both to a square of that side. A sensitivity-check escape hatch.
"""

from __future__ import annotations

import warnings
from typing import Literal, Sequence, Union

import numpy as np
import numpy.typing as npt

__all__ = [
    "DEFAULT_PIXEL_METRIC_RESOLUTION",
    "LITERATURE_CONVENTION",
    "PATCHCORE_CROP",
    "PATCHCORE_RESIZE",
    "PixelMetricResolution",
    "prepare_pixel_metric_inputs",
    "resize_anomaly_map",
]

#: ``"native"``, ``"patchcore_224"``, or a positive integer side length.
PixelMetricResolution = Union[Literal["native", "patchcore_224"], int]

#: The project default, recorded as ADR-010.
DEFAULT_PIXEL_METRIC_RESOLUTION: PixelMetricResolution = "native"

#: The literature convention, reproducing PatchCore's repository. Baseline
#: sanity checks only — see :func:`prepare_pixel_metric_inputs`.
LITERATURE_CONVENTION: PixelMetricResolution = "patchcore_224"

#: PatchCore's defaults: ``resize=256``, ``imagesize=224``
#: (``src/patchcore/datasets/mvtec.py``, lines 45-46).
PATCHCORE_RESIZE = 256
PATCHCORE_CROP = 224


def _interpolate(array: np.ndarray, shape: tuple[int, int], *, order: int) -> np.ndarray:
    """Resize a 2-D array to ``shape``.

    ``order=1`` is bilinear, for anomaly maps. ``order=0`` is nearest-neighbour,
    which is the only correct choice for a label mask: anything higher invents
    fractional labels at region boundaries.

    Uses ``torch.nn.functional.interpolate`` so that resizing here matches the
    resizing the feature pipeline itself performs, with ``align_corners=False``
    as in the convention both PatchCore and AnomalyDINO follow. torch is imported
    lazily to keep ``fsad.eval.metrics`` importable without it.
    """
    if array.shape == shape:
        return array

    import torch

    mode = "bilinear" if order == 1 else "nearest"
    tensor = torch.as_tensor(np.ascontiguousarray(array), dtype=torch.float32)
    tensor = tensor[None, None]
    kwargs = {"align_corners": False} if mode == "bilinear" else {}
    out = torch.nn.functional.interpolate(tensor, size=shape, mode=mode, **kwargs)
    result = out[0, 0].numpy()
    if order == 0:
        return result.astype(array.dtype, copy=False)
    return result


def resize_anomaly_map(
    anomaly_map: npt.ArrayLike, shape: tuple[int, int]
) -> np.ndarray:
    """Bilinearly resize one anomaly map to ``shape``.

    Scores are interpolated, not re-ranked, so a monotone transform of the map
    stays monotone. The result is float32.
    """
    arr = np.asarray(anomaly_map)
    if arr.ndim != 2:
        raise ValueError(f"anomaly_map must be 2-D, got shape {arr.shape}")
    return _interpolate(arr.astype(np.float32, copy=False), shape, order=1)


def prepare_pixel_metric_inputs(
    masks: Sequence[npt.ArrayLike],
    anomaly_maps: Sequence[npt.ArrayLike],
    resolution: PixelMetricResolution = DEFAULT_PIXEL_METRIC_RESOLUTION,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Bring masks and anomaly maps to a common resolution for pixel metrics.

    Call this **before** :func:`fsad.eval.metrics.pixel_auroc` or
    :func:`fsad.eval.metrics.aupro`. Those functions deliberately refuse
    mismatched shapes rather than resizing silently, because a silent resize
    would hide a transposed or misaligned map; this is the one place allowed to
    change a resolution, and it says what it did.

    Args:
        masks: Per-image ground-truth masks, each 2-D. Non-zero is anomalous.
        anomaly_maps: Per-image anomaly maps, each 2-D. May be any size.
        resolution: ``"native"`` (default) upsamples each map to its own mask's
            shape and leaves masks untouched. A positive integer ``R`` resizes
            **both** to ``(R, R)``, masks by nearest-neighbour.

    Returns:
        ``(masks, anomaly_maps)`` as lists of 2-D arrays at a common resolution.

    Raises:
        ValueError: on a bad ``resolution``, a non-2-D input, or a length
            mismatch between the two sequences.

    Downsampling masks is lossy and warns. Reducing a 1024x1024 mask to 256x256
    discards a 2x2 defect entirely under nearest-neighbour sampling, which does
    not merely blur AUPRO but *removes a region from its denominator*. The
    warning names how many regions disappeared, so the cost is visible in the
    log rather than inferred later from a suspiciously good number.
    """
    masks_l = [np.asarray(m) for m in masks]
    maps_l = [np.asarray(a) for a in anomaly_maps]
    if len(masks_l) != len(maps_l):
        raise ValueError(
            f"masks and anomaly_maps differ in length: {len(masks_l)} vs {len(maps_l)}"
        )
    if not masks_l:
        raise ValueError("masks is empty")
    for i, (m, a) in enumerate(zip(masks_l, maps_l)):
        if m.ndim != 2:
            raise ValueError(f"masks[{i}] must be 2-D, got shape {m.shape}")
        if a.ndim != 2:
            raise ValueError(f"anomaly_maps[{i}] must be 2-D, got shape {a.shape}")

    if resolution == "native":
        out_maps = [
            resize_anomaly_map(a, m.shape) for m, a in zip(masks_l, maps_l)
        ]
        return masks_l, out_maps

    if resolution == LITERATURE_CONVENTION:
        out_masks, out_maps = _apply_patchcore_convention(masks_l, maps_l)
        lost = _regions_lost(masks_l, out_masks)
        warnings.warn(
            "resolution='patchcore_224' reproduces PatchCore's evaluation "
            "geometry (resize 256, centre-crop 224, masks included) and is for "
            "baseline sanity checks against published numbers only. Results from "
            "it must be labelled as a literature-convention run and must not be "
            "reported as a headline number (ADR-010)."
            + (
                f" It also removed {lost} ground-truth region(s) entirely, via "
                "the centre crop and boundary erosion."
                if lost
                else ""
            ),
            RuntimeWarning,
            stacklevel=2,
        )
        return out_masks, out_maps

    if isinstance(resolution, bool) or not isinstance(resolution, int):
        raise ValueError(
            "resolution must be 'native', 'patchcore_224' or a positive int, "
            f"got {resolution!r}"
        )
    if resolution < 1:
        raise ValueError(f"resolution must be >= 1, got {resolution}")

    target = (resolution, resolution)
    out_masks = [_interpolate(m, target, order=0) for m in masks_l]
    out_maps = [resize_anomaly_map(a, target) for a in maps_l]

    lost = _regions_lost(masks_l, out_masks)
    if lost:
        warnings.warn(
            f"resizing ground-truth masks to {resolution}x{resolution} removed "
            f"{lost} ground-truth region(s) entirely; AUPRO averages over "
            "regions, so those defects have left its denominator rather than "
            "merely being blurred. Prefer resolution='native' (ADR-010).",
            RuntimeWarning,
            stacklevel=2,
        )
    return out_masks, out_maps


def _regions_lost(before: Sequence[np.ndarray], after: Sequence[np.ndarray]) -> int:
    """How many connected ground-truth regions vanished in a resize."""
    try:
        from scipy.ndimage import label
    except ImportError:  # pragma: no cover - scipy is a hard dependency
        return 0
    structure = np.ones((3, 3), dtype=int)
    n_before = sum(int(label(m != 0, structure)[1]) for m in before)
    n_after = sum(int(label(m != 0, structure)[1]) for m in after)
    return max(0, n_before - n_after)


def _resize_smaller_edge(array: np.ndarray, size: int, *, order: int) -> np.ndarray:
    """Scale so the shorter side becomes ``size``, preserving aspect ratio.

    This is ``torchvision.transforms.Resize(size)`` semantics for an integer
    argument. MVTec AD images are square, so in practice this is a plain square
    resize; the general form is kept so VisA, whose images need not be square,
    behaves the same way.
    """
    h, w = array.shape
    if h <= w:
        new_h, new_w = size, max(1, int(round(size * w / h)))
    else:
        new_h, new_w = max(1, int(round(size * h / w))), size
    return _interpolate(array, (new_h, new_w), order=order)


def _center_crop(array: np.ndarray, size: int) -> np.ndarray:
    """Crop a centred ``size x size`` square, as ``transforms.CenterCrop``."""
    h, w = array.shape
    if h < size or w < size:
        raise ValueError(
            f"cannot centre-crop {size}x{size} from a {h}x{w} array"
        )
    top = (h - size) // 2
    left = (w - size) // 2
    return array[top : top + size, left : left + size]


def _apply_patchcore_convention(
    masks: Sequence[np.ndarray], maps: Sequence[np.ndarray]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Reproduce PatchCore's evaluation geometry, masks included.

    Faithful to ``amazon-science/patchcore-inspection`` as of the ``main``
    branch:

    * ``src/patchcore/datasets/mvtec.py`` lines 74-87 apply the **same**
      ``Resize(256) -> CenterCrop(224) -> ToTensor()`` chain to the image and to
      the mask. ``transforms.Resize`` defaults to **bilinear**, so mask
      boundaries become fractional rather than staying binary.
    * ``src/patchcore/metrics.py`` lines 48 and 51 then pass
      ``ground_truth_masks.astype(int)`` to scikit-learn. ``astype(int)``
      truncates toward zero, and ``ToTensor`` has put the mask in ``[0, 1]``, so
      **only pixels that survive interpolation at exactly 1.0 count as
      anomalous**. That is reproduced here as ``>= 1.0``.
    * The anomaly map is upsampled to the network input, not the dataset image:
      ``src/patchcore/patchcore.py`` lines 73-74 construct
      ``RescaleSegmentor(target_size=input_shape[-2:])``, i.e. 224x224, and
      ``src/patchcore/common.py`` lines 199-201 interpolate bilinearly with
      ``align_corners=False``.

    Two consequences are worth stating plainly, because they are easy to miss
    and they bound what a comparison against PatchCore's published pixel numbers
    can mean:

    1. **The centre crop discards the image border.** Going from a 256 resize to
       a 224 crop drops 16 pixels on each edge, about 12.5% of each axis. A
       defect lying in that band is removed from the evaluation entirely.
    2. **Thin regions disappear.** The mask is reduced to the 256 grid before
       cropping, so a defect thinner than the reduction factor vanishes outright:
       a 2x60 line in a 1024x1024 mask leaves zero surviving pixels, and a 5x5
       blob in a 900x900 mask leaves one. Solid blocks keep roughly their area
       scaled by ``(256 / side) ** 2`` (measured ratios 0.95-1.01 across MVTec's
       side lengths), so this is the loss of *small* regions rather than a
       uniform erosion of every boundary. For AUPRO, which weights regions
       equally, losing a thin scratch is the more damaging of the two.

    Gaussian smoothing (sigma=4, ``common.py`` line 190) is *not* applied here:
    it belongs to producing the anomaly map, not to resizing it for scoring.
    """
    out_masks: list[np.ndarray] = []
    out_maps: list[np.ndarray] = []
    for mask, amap in zip(masks, maps):
        m = _resize_smaller_edge(mask.astype(np.float32), PATCHCORE_RESIZE, order=1)
        m = _center_crop(m, PATCHCORE_CROP)
        # PatchCore's masks arrive in [0, 1] via ToTensor, then astype(int).
        if mask.max() > 1:
            m = m / float(mask.max())
        out_masks.append((m >= 1.0).astype(np.uint8))

        a = _interpolate(
            amap.astype(np.float32), (PATCHCORE_CROP, PATCHCORE_CROP), order=1
        )
        out_maps.append(a)
    return out_masks, out_maps
