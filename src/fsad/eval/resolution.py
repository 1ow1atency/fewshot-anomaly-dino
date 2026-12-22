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
* Neither PatchCore nor AnomalyDINO states the resolution it scores at, so
  matching a resized convention would not buy comparability anyway.
"""

from __future__ import annotations

import warnings
from typing import Literal, Sequence, Union

import numpy as np
import numpy.typing as npt

__all__ = [
    "DEFAULT_PIXEL_METRIC_RESOLUTION",
    "PixelMetricResolution",
    "prepare_pixel_metric_inputs",
    "resize_anomaly_map",
]

#: ``"native"`` or a positive integer side length.
PixelMetricResolution = Union[Literal["native"], int]

#: The project default, recorded as ADR-010.
DEFAULT_PIXEL_METRIC_RESOLUTION: PixelMetricResolution = "native"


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

    if isinstance(resolution, bool) or not isinstance(resolution, int):
        raise ValueError(
            f"resolution must be 'native' or a positive int, got {resolution!r}"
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
