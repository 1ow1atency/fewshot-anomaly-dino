"""Evaluation metrics for anomaly detection.

Four metrics, matching ``docs/research_plan.md`` §3.1:

``image_auroc``
    Image-level AUROC. The primary endpoint of every experiment.
``pixel_auroc``
    Pixel-level AUROC, computed in bounded memory so a full MVTec AD category
    test set fits in a Kaggle session.
``aupro``
    Area under the per-region overlap curve, integrated to an FPR limit and
    normalised by it. Replicates the official MVTec AD definition.
``f1_max``
    Best-threshold image-level F1. **Reporting-only** — see the warning on the
    function itself.

Conventions shared by every function here:

* A *mask* is anomalous wherever it is non-zero. This follows the official MVTec
  scorer, which derives labels as ``int(np.any(x > 0))`` rather than assuming
  masks are strictly ``{0, 255}``; a mirror that stored masks as ``{0, 1}``
  therefore scores identically.
* Higher scores mean *more anomalous*.
* Metrics that are mathematically undefined for the input given (no positives,
  no negatives, no ground-truth regions) return ``float('nan')`` with a warning
  rather than raising. A single degenerate category must not abort a sweep of
  thousands of cells; ``nan`` propagates visibly into the results file instead.
"""

from __future__ import annotations

import warnings
from bisect import bisect
from typing import Iterable, Sequence

import numpy as np
import numpy.typing as npt

__all__ = [
    "image_auroc",
    "pixel_auroc",
    "aupro",
    "f1_max",
    "pro_curve",
    "trapezoid",
]

ArrayLike = npt.ArrayLike


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #


def _as_1d(values: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        arr = arr.reshape(-1) if arr.ndim == 0 else arr
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {np.shape(values)}")
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    return arr


def _iter_maps(maps: ArrayLike | Sequence[ArrayLike], name: str) -> list[np.ndarray]:
    """Normalise a set of per-image 2-D maps to a list of 2-D arrays.

    Accepts a 3-D array ``(n, h, w)`` or any sequence of 2-D arrays. Image
    shapes may differ between entries: unlike the official implementation, which
    allocates one ``(n, h, w)`` block and therefore requires a uniform shape,
    nothing here depends on the images sharing a size.
    """
    if isinstance(maps, np.ndarray) and maps.ndim == 3:
        out = [maps[i] for i in range(maps.shape[0])]
    elif isinstance(maps, np.ndarray) and maps.ndim == 2:
        raise ValueError(
            f"{name} is a single 2-D array; pass a sequence of maps or a 3-D "
            "array. For one image, wrap it: [image_map]"
        )
    else:
        out = [np.asarray(m) for m in maps]  # type: ignore[union-attr]

    if not out:
        raise ValueError(f"{name} is empty")
    for i, m in enumerate(out):
        if m.ndim != 2:
            raise ValueError(f"{name}[{i}] must be 2-D, got shape {m.shape}")
        if m.size == 0:
            raise ValueError(f"{name}[{i}] is empty")
    return out


def _check_pairs(
    masks: Sequence[np.ndarray], maps: Sequence[np.ndarray]
) -> None:
    if len(masks) != len(maps):
        raise ValueError(
            f"masks and anomaly_maps differ in length: {len(masks)} vs {len(maps)}"
        )
    for i, (gt, am) in enumerate(zip(masks, maps)):
        if gt.shape != am.shape:
            raise ValueError(
                f"masks[{i}] has shape {gt.shape} but anomaly_maps[{i}] has "
                f"shape {am.shape}; anomaly maps must be at ground-truth "
                "resolution (upsample the map, never downsample the mask)"
            )


# --------------------------------------------------------------------------- #
# Image-level AUROC
# --------------------------------------------------------------------------- #


def image_auroc(labels: ArrayLike, scores: ArrayLike) -> float:
    """Image-level AUROC.

    Args:
        labels: Ground-truth labels, one per image. Non-zero means anomalous,
            matching the official MVTec convention.
        scores: Real-valued anomaly score per image; higher is more anomalous.

    Returns:
        AUROC in ``[0, 1]``, or ``nan`` if either class is absent.

    Ties are handled by the standard rank method: a tied positive/negative pair
    contributes 0.5. This agrees with ``sklearn.metrics.roc_auc_score`` and with
    the official MVTec classification ROC, which keeps only the final point at
    each distinct score before integrating.
    """
    y = _as_1d(labels, "labels")
    s = _as_1d(scores, "scores").astype(np.float64, copy=False)
    if y.size != s.size:
        raise ValueError(f"labels and scores differ in length: {y.size} vs {s.size}")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores contains non-finite values")

    pos = y != 0
    n_pos = int(pos.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        warnings.warn(
            f"image_auroc is undefined with {n_pos} anomalous and {n_neg} "
            "normal images; returning nan",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan")

    # Mann-Whitney U via average ranks, which gives tied pairs their 0.5.
    order = np.argsort(s, kind="stable")
    ranks = np.empty(s.size, dtype=np.float64)
    sorted_scores = s[order]
    # Average the ranks within each run of equal scores.
    start = 0
    for end in np.flatnonzero(np.diff(sorted_scores) != 0).tolist() + [s.size - 1]:
        ranks[order[start : end + 1]] = 0.5 * (start + end) + 1.0
        start = end + 1

    rank_sum = float(ranks[pos].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


# --------------------------------------------------------------------------- #
# Pixel-level AUROC
# --------------------------------------------------------------------------- #

#: Default histogram resolution for :func:`pixel_auroc`.
DEFAULT_PIXEL_AUROC_BINS = 1 << 16


def pixel_auroc(
    masks: ArrayLike | Sequence[ArrayLike],
    anomaly_maps: ArrayLike | Sequence[ArrayLike],
    *,
    n_bins: int = DEFAULT_PIXEL_AUROC_BINS,
    exact: bool = False,
) -> float:
    """Pixel-level AUROC, in memory bounded by ``n_bins`` rather than by pixels.

    Args:
        masks: Per-image ground-truth masks; non-zero is anomalous.
        anomaly_maps: Per-image anomaly maps at the same resolution.
        n_bins: Score histogram resolution. Ignored when ``exact``.
        exact: Accumulate every pixel score and compute the exact AUROC. Only
            for small inputs and for tests — see the memory note below.

    Returns:
        AUROC in ``[0, 1]``, or ``nan`` if no anomalous or no normal pixel
        exists across the whole input.

    Memory. The exact computation needs a global ordering of every pixel score.
    For the largest MVTec AD category test sets (*screw*, *zipper* and *cable*
    are each roughly 1.5-1.7e8 pixels at native resolution) that is several
    gigabytes for the scores and their sort indices together, which is a poor use
    of a 16 GB Kaggle session. The default path instead makes **two streaming
    passes** over the images, holding only a ``2 x n_bins`` histogram — 1 MiB at
    the default resolution, independent of image count or size.

    Accuracy, measured. Binning is the only approximation, and it is one-sided:
    scores landing in the same bin are treated as tied and so contribute 0.5
    instead of 0 or 1. The error is therefore at most ``t / (2 * P * N)`` where
    ``t`` counts positive-negative pairs sharing a bin, ``P`` the anomalous
    pixels and ``N`` the normal ones.

    At the default 65,536 bins, against exact ``sklearn.roc_auc_score`` on
    category-scale synthetic data — 20 images of 256x256, 1.31e6 pixels, defects
    of 3, 12 and 48 pixels a side, some images anomaly-free — the **measured
    maximum absolute error over eight seeds is 6.3e-8**. Coarser settings on the
    same data: 2.3e-8 at 16,384 bins and 5.0e-7 at 4,096.
    ``test_pixel_auroc_large_case_matches_sklearn`` pins this at ``1e-4``, six
    thousand times the measured worst case, so the test fails on a real
    regression rather than on noise.

    Heavily tied inputs are **more** accurate, not less: when scores take only a
    few distinct values those ties are genuine, not binning artefacts, and the
    result agrees with sklearn to ``1e-16``. Binning only costs anything where
    distinct values collide.

    The bound is *relative to the number of pairs*, so it is loosest on tiny
    inputs: with 70 anomalous and 362 normal pixels, one accidental collision
    moves the result by ``0.5 / (70 * 362)``, about ``2e-5``. On a real category
    ``P * N`` is of order ``1e14`` and the approximation sits far below any digit
    this project quotes. It remains an approximation, so ``exact=True`` exists
    and is what the tests compare against; pass it for small inputs, where it
    costs nothing anyway.

    Resolution. This function requires maps already at mask resolution and
    refuses a mismatch rather than resizing, so that a transposed or misaligned
    map fails loudly. Use
    :func:`fsad.eval.resolution.prepare_pixel_metric_inputs` to bring the two to
    a common size; ADR-010 records the project default of ``"native"``.

    The input sequences are iterated **twice** (once to find the score range,
    once to fill the histogram), so a one-shot generator is not acceptable; pass
    a sequence.
    """
    gts = _iter_maps(masks, "masks")
    ams = _iter_maps(anomaly_maps, "anomaly_maps")
    _check_pairs(gts, ams)

    if exact:
        flat_scores = np.concatenate([am.reshape(-1).astype(np.float64) for am in ams])
        flat_labels = np.concatenate([(gt.reshape(-1) != 0) for gt in gts])
        return image_auroc(flat_labels, flat_scores)

    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")

    # Pass 1: global score range, and whether both classes occur at all.
    lo = np.inf
    hi = -np.inf
    n_pos = 0
    n_neg = 0
    for gt, am in zip(gts, ams):
        if not np.all(np.isfinite(am)):
            raise ValueError("anomaly_maps contains non-finite values")
        lo = min(lo, float(am.min()))
        hi = max(hi, float(am.max()))
        k = int(np.count_nonzero(gt))
        n_pos += k
        n_neg += gt.size - k

    if n_pos == 0 or n_neg == 0:
        warnings.warn(
            f"pixel_auroc is undefined with {n_pos} anomalous and {n_neg} "
            "normal pixels; returning nan",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan")

    if hi == lo:
        # Every pixel carries the same score: all pairs are tied.
        return 0.5

    # Pass 2: histogram positives and negatives over a shared bin grid.
    pos_hist = np.zeros(n_bins, dtype=np.int64)
    neg_hist = np.zeros(n_bins, dtype=np.int64)
    scale = n_bins / (hi - lo)
    for gt, am in zip(gts, ams):
        idx = ((am.reshape(-1).astype(np.float64) - lo) * scale).astype(np.int64)
        np.clip(idx, 0, n_bins - 1, out=idx)
        anomalous = gt.reshape(-1) != 0
        pos_hist += np.bincount(idx[anomalous], minlength=n_bins)
        neg_hist += np.bincount(idx[~anomalous], minlength=n_bins)

    return _auroc_from_histograms(pos_hist, neg_hist)


def _auroc_from_histograms(pos_hist: np.ndarray, neg_hist: np.ndarray) -> float:
    """AUROC from per-bin class counts, treating same-bin scores as ties."""
    n_pos = int(pos_hist.sum())
    n_neg = int(neg_hist.sum())
    # Negatives strictly below each bin, plus half the negatives inside it.
    neg_below = np.concatenate(([0], np.cumsum(neg_hist)[:-1])).astype(np.float64)
    concordant = float(np.sum(pos_hist * neg_below))
    tied = 0.5 * float(np.sum(pos_hist.astype(np.float64) * neg_hist))
    return (concordant + tied) / (float(n_pos) * float(n_neg))


# --------------------------------------------------------------------------- #
# AUPRO
# --------------------------------------------------------------------------- #


def trapezoid(x: ArrayLike, y: ArrayLike, x_max: float | None = None) -> float:
    """Trapezoidal integral of ``y`` over ``x``, optionally capped at ``x_max``.

    Reimplements the ``trapezoid`` helper of MVTec's official evaluation code
    (``mvtec_ad_evaluation/generic_util.py``), including its interpolated
    correction term when ``x_max`` falls between two samples. ``numpy.trapezoid``
    cannot express that upper bound, which is why this exists.

    ``x`` must be sorted ascending. Non-finite points are dropped, as upstream.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape:
        raise ValueError(f"x and y differ in shape: {xa.shape} vs {ya.shape}")

    finite = np.isfinite(xa) & np.isfinite(ya)
    if not finite.all():
        warnings.warn(
            "trapezoid received non-finite values; integrating the finite ones",
            RuntimeWarning,
            stacklevel=2,
        )
        xa, ya = xa[finite], ya[finite]

    correction = 0.0
    if x_max is not None:
        if x_max not in xa:
            ins = bisect(xa.tolist(), x_max)
            if not 0 < ins < len(xa):
                raise ValueError(
                    f"x_max={x_max} lies outside the range of x "
                    f"[{xa[0]}, {xa[-1]}]"
                )
            y_interp = ya[ins - 1] + (
                (ya[ins] - ya[ins - 1])
                * (x_max - xa[ins - 1])
                / (xa[ins] - xa[ins - 1])
            )
            correction = 0.5 * (y_interp + ya[ins - 1]) * (x_max - xa[ins - 1])
        keep = xa <= x_max
        xa, ya = xa[keep], ya[keep]

    return float(np.sum(0.5 * (ya[1:] + ya[:-1]) * (xa[1:] - xa[:-1])) + correction)


def pro_curve(
    masks: ArrayLike | Sequence[ArrayLike],
    anomaly_maps: ArrayLike | Sequence[ArrayLike],
) -> tuple[np.ndarray, np.ndarray]:
    """The (FPR, PRO) curve underlying :func:`aupro`.

    Returns:
        ``(fprs, pros)``, both ascending and spanning ``(0, 0)`` to ``(1, 1)``.

    See :func:`aupro` for the definition and its source.
    """
    gts = _iter_maps(masks, "masks")
    ams = _iter_maps(anomaly_maps, "anomaly_maps")
    _check_pairs(gts, ams)

    try:
        from scipy.ndimage import label
    except ImportError as exc:  # pragma: no cover - scipy is a hard dependency
        raise ImportError(
            "aupro requires scipy for connected-component labelling"
        ) from exc

    # 8-connectivity, as in the official implementation.
    structure = np.ones((3, 3), dtype=int)

    total_px = sum(gt.size for gt in gts)
    scores_flat = np.empty(total_px, dtype=np.float64)
    ok_flat = np.empty(total_px, dtype=bool)
    pro_w_flat = np.zeros(total_px, dtype=np.float64)

    n_regions = 0
    n_ok = 0
    at = 0
    for gt, am in zip(gts, ams):
        if not np.all(np.isfinite(am)):
            raise ValueError("anomaly_maps contains non-finite values")
        size = gt.size
        sl = slice(at, at + size)

        labelled, n_comp = label(gt != 0, structure)
        n_regions += int(n_comp)

        ok_mask = labelled == 0
        n_ok += int(ok_mask.sum())

        scores_flat[sl] = am.reshape(-1)
        ok_flat[sl] = ok_mask.reshape(-1)

        if n_comp:
            # Each region contributes 1/|region| per covered pixel, so every
            # region carries equal weight regardless of its size.
            sizes = np.bincount(labelled.reshape(-1), minlength=n_comp + 1)
            weights = np.zeros(n_comp + 1, dtype=np.float64)
            np.divide(1.0, sizes[1:], out=weights[1:], where=sizes[1:] > 0)
            pro_w_flat[sl] = weights[labelled.reshape(-1)]
        at += size

    if n_regions == 0 or n_ok == 0:
        warnings.warn(
            f"the PRO curve is undefined with {n_regions} ground-truth regions "
            f"and {n_ok} normal pixels; returning an empty curve",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.array([]), np.array([])

    # Sort by descending score: thresholds sweep from strictest to loosest.
    order = np.argsort(scores_flat, kind="stable")[::-1]
    scores_sorted = scores_flat[order]
    fprs = np.cumsum(ok_flat[order], dtype=np.float64) / n_ok
    pros = np.cumsum(pro_w_flat[order], dtype=np.float64) / n_regions
    del order

    # Collapse runs of equal scores to their final point: that point accounts
    # for every change the threshold makes.
    keep = np.append(np.diff(scores_sorted) != 0, True)
    fprs = np.clip(fprs[keep], None, 1.0)
    pros = np.clip(pros[keep], None, 1.0)

    zero, one = np.array([0.0]), np.array([1.0])
    return np.concatenate((zero, fprs, one)), np.concatenate((zero, pros, one))


def aupro(
    masks: ArrayLike | Sequence[ArrayLike],
    anomaly_maps: ArrayLike | Sequence[ArrayLike],
    fpr_limit: float = 0.3,
) -> float:
    """Area under the per-region overlap (PRO) curve, normalised to ``[0, 1]``.

    Args:
        masks: Per-image ground-truth masks; non-zero is anomalous.
        anomaly_maps: Per-image anomaly maps at the same resolution.
        fpr_limit: Upper integration limit on the false-positive rate. The
            official default is ``0.3`` and is what the literature reports; see
            ``docs/datasets.md`` §1.7.

    Returns:
        AUPRO in ``[0, 1]``, or ``nan`` when the ground truth contains no
        anomalous region at all.

    Definition, and why it is not pixel AUROC. At each threshold, PRO is the
    mean fraction of each ground-truth *region* that the prediction covers.
    Averaging over regions rather than pixels gives a 20-pixel scratch the same
    weight as a 2000-pixel stain, so a detector cannot score well by finding
    only the large defects. The curve is then integrated against FPR up to
    ``fpr_limit`` and divided by it, so a perfect detector scores 1.0.

    Source. This replicates the official MVTec AD evaluation code, specifically
    ``compute_pro`` in ``mvtec_ad_evaluation/pro_curve_util.py`` together with
    ``trapezoid`` in ``generic_util.py``, distributed from
    https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_ad_evaluation.tar.xz
    and described at
    https://www.mvtec.com/company/research/datasets/mvtec-ad
    The accompanying paper is Bergmann, Fauser, Sattlegger and Steger, *MVTec AD
    - A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*,
    CVPR 2019. The behaviours reproduced deliberately are:

    * connected components under **8-connectivity** (a ``3 x 3`` structuring
      element of ones);
    * ground-truth regions **pooled across all images**, so the denominator is
      the total region count, not a per-image mean;
    * the FPR denominator counting every pixel outside any region, anomaly-free
      images included;
    * collapsing tied scores to the final curve point at that threshold;
    * clamping the curve to end at ``(1, 1)``;
    * the interpolated trapezoidal correction at ``fpr_limit``.

    This implementation is *not* a copy of that code: it accepts images of
    differing sizes, accumulates in float64 throughout where the original casts
    the FPR axis to float32, and derives region sizes with ``bincount`` instead
    of a Python loop over regions. ``tests/test_metrics.py`` pins it against
    reference values generated by the official code and documents the measured
    tolerance.

    Resolution. Masks and maps must already share a resolution; use
    :func:`fsad.eval.resolution.prepare_pixel_metric_inputs` first. AUPRO is the
    metric most sensitive to this choice, because downsampling a mask can delete
    a small region outright and so remove it from the denominator. ADR-010
    records the project default of ``"native"``, which never resizes a mask.
    """
    if not 0.0 < fpr_limit <= 1.0:
        raise ValueError(f"fpr_limit must be in (0, 1], got {fpr_limit}")

    fprs, pros = pro_curve(masks, anomaly_maps)
    if fprs.size == 0:
        return float("nan")
    return trapezoid(fprs, pros, x_max=fpr_limit) / fpr_limit


# --------------------------------------------------------------------------- #
# F1-max  (REPORTING ONLY)
# --------------------------------------------------------------------------- #


def f1_max(labels: ArrayLike, scores: ArrayLike) -> tuple[float, float]:
    """Best image-level F1 over all thresholds, and the threshold achieving it.

    .. warning::

       **Reporting-only. This uses test labels and must never set an operating
       threshold.**

       The returned threshold is the one that maximises F1 *on the data passed
       in*. If that data is a test set — which for this project it always is,
       since no other split carries anomaly labels — then the threshold has been
       fitted on the test set, and any detector deployed with it reports an
       optimistically biased score. Rule 2 of ``CLAUDE.md`` forbids using test
       data for threshold selection, and ``docs/research_plan.md`` §3.2 labels
       oracle quantities as not achievable in deployment.

       So: quote F1-max as an upper bound for comparison with papers that
       report it. Do **not** pass the second return value to the demo app, the
       API, or any config. The app must derive its threshold from the support
       images, which are normal-only and carry no labels to overfit.

    Args:
        labels: Ground-truth labels, one per image; non-zero means anomalous.
        scores: Real-valued anomaly score per image; higher is more anomalous.

    Returns:
        ``(f1, threshold)``. Predictions are ``scores >= threshold``. Returns
        ``(nan, nan)`` when no image is anomalous, where F1 is undefined.
    """
    y = _as_1d(labels, "labels")
    s = _as_1d(scores, "scores").astype(np.float64, copy=False)
    if y.size != s.size:
        raise ValueError(f"labels and scores differ in length: {y.size} vs {s.size}")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores contains non-finite values")

    pos = y != 0
    n_pos = int(pos.sum())
    if n_pos == 0:
        warnings.warn(
            "f1_max is undefined with no anomalous images; returning nan",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan"), float("nan")

    # Sweep thresholds descending: each distinct score becomes a candidate.
    order = np.argsort(s, kind="stable")[::-1]
    s_sorted = s[order]
    tp = np.cumsum(pos[order])
    predicted_positive = np.arange(1, s.size + 1, dtype=np.int64)

    # Only evaluate at the last index of each run of equal scores, since a
    # threshold cannot separate equal scores.
    keep = np.append(np.diff(s_sorted) != 0, True)
    tp_k = tp[keep].astype(np.float64)
    pp_k = predicted_positive[keep].astype(np.float64)

    f1 = 2.0 * tp_k / (pp_k + n_pos)
    best = int(np.argmax(f1))
    return float(f1[best]), float(s_sorted[keep][best])
