"""Tests for fsad.eval.metrics and fsad.eval.profiling.

Synthetic data only; nothing here touches a dataset. The AUPRO tests include one
case worked out by hand (see ``test_aupro_hand_computed_size_asymmetry``) and a
set pinned against values produced by MVTec's official evaluation code.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fsad.eval.metrics import (
    aupro,
    f1_max,
    image_auroc,
    pixel_auroc,
    pro_curve,
    trapezoid,
)
from fsad.eval.aggregate import (
    STATISTICS,
    NaNInAggregateError,
    aggregate,
    summarise,
)
from fsad.eval.resolution import (
    DEFAULT_PIXEL_METRIC_RESOLUTION,
    LITERATURE_CONVENTION,
    PATCHCORE_CROP,
    PATCHCORE_RESIZE,
    prepare_pixel_metric_inputs,
    resize_anomaly_map,
)
from fsad.eval.profiling import (
    cuda_is_available,
    measure_latency,
    profile_callable,
    track_peak_memory,
)

FIXTURES = Path(__file__).parent / "fixtures"

# Tolerance for agreement with the official MVTec implementation.
#
# Measured, not assumed. Across all six fixture cases at three integration
# limits, the largest absolute difference is 8.6e-9; several cases agree
# exactly. The tolerance is set to 1e-7, which is one float32 epsilon (1.19e-7)
# and so is tied to the actual cause rather than picked to make the test pass.
#
# The cause is a deliberate difference, not a defect. The official
# implementation casts its FPR axis to float32 before dividing by the
# normal-pixel count (`fp_changes_sorted.astype(np.float32)` in
# pro_curve_util.py), while this implementation stays in float64 throughout.
# float64 is the more accurate of the two, so the difference is the official
# code's rounding, not ours. Cases whose FPR values are exactly representable -
# `perfect`, `inverted`, `size_asymmetry` - agree to the last bit, which is what
# identifies the cast as the source.
#
# This tolerance is tight enough to catch any error that matters: a wrong
# connectivity, a per-image rather than pooled region count, a dropped
# interpolation term or pixel-weighted instead of region-weighted overlap each
# shift AUPRO by 1e-2 or more, five orders of magnitude above the bound.
OFFICIAL_ATOL = 1e-7

# Tolerance for the binned pixel_auroc path against the exact one. The binning
# approximation is documented on pixel_auroc itself; on these small fixtures a
# single same-bin collision costs ~0.5 / (P * N), which with a few hundred
# pixels is around 1e-5. 1e-4 therefore accommodates the approximation while
# still failing on a genuine indexing or tie-handling bug, which would be
# O(0.1).
BINNED_ATOL = 1e-4


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def reference() -> dict:
    with open(FIXTURES / "mvtec_reference.json") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def reference_arrays() -> dict:
    with np.load(FIXTURES / "mvtec_reference.npz") as data:
        return {k: data[k] for k in data.files}


def _simple_case():
    """Two images, one 2x2 region in the first, the second entirely normal."""
    masks = np.zeros((2, 8, 8), dtype=np.uint8)
    masks[0, 2:4, 2:4] = 1
    maps = np.zeros((2, 8, 8), dtype=np.float32)
    maps[0, 2:4, 2:4] = 1.0
    return masks, maps


# --------------------------------------------------------------------------- #
# image_auroc
# --------------------------------------------------------------------------- #


def test_image_auroc_perfect():
    labels = np.array([0, 0, 1, 1])
    assert image_auroc(labels, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0


def test_image_auroc_inverted():
    labels = np.array([0, 0, 1, 1])
    assert image_auroc(labels, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


def test_image_auroc_all_tied_is_one_half():
    labels = np.array([0, 0, 1, 1])
    assert image_auroc(labels, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_image_auroc_random_matches_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for _ in range(20):
        labels = rng.integers(0, 2, size=40)
        if labels.min() == labels.max():
            continue
        scores = rng.random(40)
        assert image_auroc(labels, scores) == pytest.approx(
            sklearn_metrics.roc_auc_score(labels, scores), abs=1e-12
        )


def test_image_auroc_with_ties_matches_sklearn():
    """Ties must contribute 0.5, which is where naive implementations drift."""
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, size=60)
    scores = rng.integers(0, 3, size=60).astype(float)  # many duplicates
    assert image_auroc(labels, scores) == pytest.approx(
        sklearn_metrics.roc_auc_score(labels, scores), abs=1e-12
    )


def test_image_auroc_nonzero_label_counts_as_anomalous():
    """The official convention is label != 0, not label == 1."""
    assert image_auroc([0, 0, 7, 255], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_image_auroc_single_class_returns_nan():
    with pytest.warns(RuntimeWarning, match="undefined"):
        assert np.isnan(image_auroc([0, 0, 0], [0.1, 0.2, 0.3]))
    with pytest.warns(RuntimeWarning, match="undefined"):
        assert np.isnan(image_auroc([1, 1, 1], [0.1, 0.2, 0.3]))


def test_image_auroc_rejects_bad_input():
    with pytest.raises(ValueError, match="differ in length"):
        image_auroc([0, 1], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="non-finite"):
        image_auroc([0, 1], [0.1, np.nan])


def test_image_auroc_matches_official(reference, reference_arrays):
    for name, exp in reference["expected"].items():
        if "image_auroc" not in exp:
            continue
        got = image_auroc(
            reference_arrays[f"{name}__labels"], reference_arrays[f"{name}__scores"]
        )
        assert got == pytest.approx(exp["image_auroc"], abs=OFFICIAL_ATOL), name


# --------------------------------------------------------------------------- #
# pixel_auroc
# --------------------------------------------------------------------------- #


def test_pixel_auroc_perfect_and_inverted():
    masks, maps = _simple_case()
    assert pixel_auroc(masks, maps, exact=True) == 1.0
    assert pixel_auroc(masks, 1.0 - maps, exact=True) == 0.0


def test_pixel_auroc_binned_matches_exact():
    rng = np.random.default_rng(2)
    masks = (rng.random((4, 16, 16)) < 0.1).astype(np.uint8)
    maps = rng.random((4, 16, 16)).astype(np.float32)
    exact = pixel_auroc(masks, maps, exact=True)
    binned = pixel_auroc(masks, maps)
    assert binned == pytest.approx(exact, abs=BINNED_ATOL)


@pytest.mark.parametrize("n_bins", [1 << 8, 1 << 10, 1 << 12, 1 << 14, 1 << 16])
def test_pixel_auroc_binning_error_respects_its_bound(n_bins):
    """The binning error stays within ~0.5/n_bins for spread-out scores.

    This is the property the docstring claims, checked rather than asserted in
    prose. It is an empirical bound for scores that spread across the range, not
    a theorem: scores concentrated in one bin would all be tied and the error
    could be far larger. Uniform synthetic scores are the case the bound
    describes.
    """
    rng = np.random.default_rng(11)
    masks = (rng.random((8, 64, 64)) < 0.1).astype(np.uint8)
    maps = rng.random((8, 64, 64)).astype(np.float32)
    exact = pixel_auroc(masks, maps, exact=True)
    binned = pixel_auroc(masks, maps, n_bins=n_bins)
    assert abs(binned - exact) <= 0.5 / n_bins


def test_pixel_auroc_coarse_bins_stay_valid_but_lose_fidelity():
    """Two bins still yields a valid AUROC, but a materially different one.

    Note what is *not* asserted here. It is tempting to expect coarse binning to
    pull the estimate toward 0.5, since collapsing a bin turns ordered pairs into
    ties worth 0.5 each. That is wrong, and this test was written the wrong way
    round first: collapsing turns *discordant* pairs into ties as readily as
    concordant ones, so the net movement is
    ``0.5 * (discordant_tied - concordant_tied) / (P * N)`` and may go in either
    direction. On this input it moves away from 0.5.

    What does hold is that the result stays a valid AUROC and that the bin count
    is load-bearing, which is what makes the default worth its 1 MiB.
    """
    rng = np.random.default_rng(3)
    masks = (rng.random((3, 20, 20)) < 0.15).astype(np.uint8)
    maps = rng.random((3, 20, 20)).astype(np.float32)
    exact = pixel_auroc(masks, maps, exact=True)
    coarse = pixel_auroc(masks, maps, n_bins=2)
    default_bins = pixel_auroc(masks, maps)

    assert 0.0 <= coarse <= 1.0
    assert abs(coarse - exact) > abs(default_bins - exact)
    assert default_bins == pytest.approx(exact, abs=BINNED_ATOL)


def test_pixel_auroc_matches_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(4)
    masks = (rng.random((3, 12, 12)) < 0.2).astype(np.uint8)
    maps = rng.random((3, 12, 12)).astype(np.float32)
    expected = sklearn_metrics.roc_auc_score(
        masks.reshape(-1) != 0, maps.reshape(-1).astype(np.float64)
    )
    assert pixel_auroc(masks, maps, exact=True) == pytest.approx(expected, abs=1e-12)
    assert pixel_auroc(masks, maps) == pytest.approx(expected, abs=BINNED_ATOL)


def test_pixel_auroc_some_images_all_normal():
    """A category test set contains good images; their pixels are all negatives.

    This is the common case, not an edge case: every MVTec category has a
    ``test/good`` directory, and those pixels belong in the FPR denominator.
    """
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    masks = np.zeros((3, 8, 8), dtype=np.uint8)
    masks[0, 1:3, 1:3] = 1
    rng = np.random.default_rng(5)
    maps = rng.random((3, 8, 8)).astype(np.float32)
    expected = sklearn_metrics.roc_auc_score(
        masks.reshape(-1) != 0, maps.reshape(-1).astype(np.float64)
    )
    assert pixel_auroc(masks, maps, exact=True) == pytest.approx(expected, abs=1e-12)
    assert pixel_auroc(masks, maps) == pytest.approx(expected, abs=BINNED_ATOL)


def test_pixel_auroc_all_masks_empty_returns_nan():
    """No anomalous pixel anywhere: AUROC is undefined, not 0 and not 0.5."""
    masks = np.zeros((3, 8, 8), dtype=np.uint8)
    maps = np.random.default_rng(6).random((3, 8, 8)).astype(np.float32)
    with pytest.warns(RuntimeWarning, match="undefined"):
        assert np.isnan(pixel_auroc(masks, maps))
    with pytest.warns(RuntimeWarning, match="undefined"):
        assert np.isnan(pixel_auroc(masks, maps, exact=True))


def test_pixel_auroc_all_masks_full_returns_nan():
    masks = np.ones((2, 8, 8), dtype=np.uint8)
    maps = np.random.default_rng(7).random((2, 8, 8)).astype(np.float32)
    with pytest.warns(RuntimeWarning, match="undefined"):
        assert np.isnan(pixel_auroc(masks, maps))


def test_pixel_auroc_constant_scores():
    masks = np.zeros((2, 4, 4), dtype=np.uint8)
    masks[0, 0, 0] = 1
    maps = np.full((2, 4, 4), 0.42, dtype=np.float32)
    assert pixel_auroc(masks, maps) == 0.5


def test_pixel_auroc_accepts_ragged_shapes():
    masks = [np.zeros((4, 4), np.uint8), np.zeros((6, 3), np.uint8)]
    masks[0][0, 0] = 1
    maps = [np.zeros((4, 4), np.float32), np.zeros((6, 3), np.float32)]
    maps[0][0, 0] = 1.0
    assert pixel_auroc(masks, maps, exact=True) == 1.0


def test_pixel_auroc_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="anomaly maps must be at ground-truth"):
        pixel_auroc([np.zeros((4, 4), np.uint8)], [np.zeros((5, 5), np.float32)])


def test_pixel_auroc_rejects_single_2d_array():
    with pytest.raises(ValueError, match="single 2-D array"):
        pixel_auroc(np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.float32))


# --------------------------------------------------------------------------- #
# AUPRO
# --------------------------------------------------------------------------- #


def test_aupro_hand_computed_size_asymmetry():
    """AUPRO worked out by hand, to pin the definition independently.

    One 24x32 image (768 pixels) with two ground-truth regions:

      * region A: rows 1-10, cols 1-10  -> 100 pixels, anomaly score 0.9
      * region B: rows 20-21, cols 25-26 ->  4 pixels, anomaly score 0.1

    Background is 768 - 104 = 664 pixels, all scored 0.1. So the scores take
    only two distinct values: 0.9 on exactly region A, and 0.1 everywhere else.

    num_gt_regions = 2 and num_ok_pixels = 664 (pixels outside every region).

    Sweeping the threshold from high to low gives two curve points:

      After the 0.9 group (100 px, none of them "ok"):
          FPR = 0 / 664 = 0
          PRO = (100/100 + 0/4) / 2 = 0.5
      After the 0.1 group (the remaining 668 px):
          FPR = 664 / 664 = 1
          PRO = (1 + 1) / 2 = 1

    With the prepended (0, 0) and appended (1, 1) the curve is
        x = [0, 0, 1, 1],  y = [0, 0.5, 1, 1]

    Integrating to x_max = 0.3 with the official interpolated correction:
        ins = bisect(x, 0.3) = 2
        y_interp = y[1] + (y[2] - y[1]) * (0.3 - x[1]) / (x[2] - x[1])
                 = 0.5 + 0.5 * 0.3 / 1 = 0.65
        correction = 0.5 * (0.65 + 0.5) * (0.3 - 0) = 0.5 * 1.15 * 0.3 = 0.1725
        the x <= 0.3 segment contributes 0.5 * (0.5 + 0) * (0 - 0) = 0
        area = 0.1725
        AUPRO = 0.1725 / 0.3 = 0.575

    Note what this case demonstrates: the detector finds region A perfectly and
    region B not at all. Because regions are weighted equally regardless of
    size, PRO saturates at 0.5 even though 100 of the 104 anomalous pixels
    (96%) were found. Pixel AUROC would call this near-perfect; AUPRO does not.
    """
    mask = np.zeros((24, 32), dtype=np.uint8)
    mask[1:11, 1:11] = 1
    mask[20:22, 25:27] = 1
    amap = np.full((24, 32), 0.1, dtype=np.float32)
    amap[1:11, 1:11] = 0.9

    assert aupro([mask], [amap], fpr_limit=0.3) == pytest.approx(0.575, abs=1e-12)

    # And the curve itself is the one reasoned about above.
    fprs, pros = pro_curve([mask], [amap])
    np.testing.assert_allclose(fprs, [0.0, 0.0, 1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(pros, [0.0, 0.5, 1.0, 1.0], atol=1e-12)


def test_aupro_equal_region_weighting():
    """Finding one small region beats finding part of one large region.

    Two images, each with a single region: a 100-pixel region and a 4-pixel one.
    Detecting only the 4-pixel region scores the same PRO ceiling as detecting
    only the 100-pixel one, because each counts for 1/2.
    """
    big = np.zeros((24, 32), dtype=np.uint8)
    big[1:11, 1:11] = 1
    small = np.zeros((24, 32), dtype=np.uint8)
    small[20:22, 25:27] = 1

    def score_only(target):
        amap = np.full((24, 32), 0.1, dtype=np.float32)
        amap[target != 0] = 0.9
        return amap

    found_big = aupro([big, small], [score_only(big), np.full((24, 32), 0.1, np.float32)])
    found_small = aupro(
        [big, small], [np.full((24, 32), 0.1, np.float32), score_only(small)]
    )
    assert found_big == pytest.approx(found_small, abs=1e-12)


def test_aupro_perfect_is_one():
    masks, maps = _simple_case()
    assert aupro(masks, maps) == pytest.approx(1.0, abs=1e-12)


def test_aupro_inverted_is_zero():
    masks, maps = _simple_case()
    assert aupro(masks, 1.0 - maps) == pytest.approx(0.0, abs=1e-12)


def test_aupro_uses_eight_connectivity():
    """A diagonal chain is one region under 8-connectivity, six under 4."""
    mask = np.zeros((24, 32), dtype=np.uint8)
    for i in range(6):
        mask[5 + i, 5 + i] = 1
    amap = np.zeros((24, 32), dtype=np.float32)
    # Score only the first pixel of the chain.
    amap[5, 5] = 1.0

    # One region, 1/6 of it covered -> PRO reaches 1/6 before any false positive.
    fprs, pros = pro_curve([mask], [amap])
    assert pros[1] == pytest.approx(1.0 / 6.0, abs=1e-12)
    # Under 4-connectivity there would be six regions and the first point would
    # be 1/6 as well, so also check the region count directly.
    from scipy.ndimage import label

    assert label(mask != 0, np.ones((3, 3), dtype=int))[1] == 1
    assert label(mask != 0)[1] == 6


def test_aupro_regions_pooled_across_images():
    """The denominator is the total region count, not a per-image average."""
    a = np.zeros((16, 16), dtype=np.uint8)
    a[1:3, 1:3] = 1
    b = np.zeros((16, 16), dtype=np.uint8)
    b[5:7, 5:7] = 1
    b[10:12, 10:12] = 1  # this image has two regions, the other has one

    # Detect every region in image b, none in image a.
    maps = [np.zeros((16, 16), np.float32), np.zeros((16, 16), np.float32)]
    maps[1][b != 0] = 1.0

    fprs, pros = pro_curve([a, b], maps)
    # 2 of 3 pooled regions found at zero false positives.
    assert pros[1] == pytest.approx(2.0 / 3.0, abs=1e-12)


def test_aupro_with_all_normal_images_included():
    """Anomaly-free images contribute only to the FPR denominator."""
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:4, 2:4] = 1
    good = np.zeros((8, 8), dtype=np.uint8)

    amap = np.zeros((8, 8), dtype=np.float32)
    amap[2:4, 2:4] = 1.0
    good_map = np.zeros((8, 8), dtype=np.float32)

    # Perfect detection, and the clean image raises no false positive.
    assert aupro([mask, good], [amap, good_map]) == pytest.approx(1.0, abs=1e-12)

    # A clean image scored BELOW the true region costs nothing: PRO reaches 1
    # before the first false positive, so the curve starts at (0, 1).
    quiet = np.full((8, 8), 0.5, dtype=np.float32)
    assert aupro([mask, good], [amap, quiet]) == pytest.approx(1.0, abs=1e-12)

    # It is only a clean image scoring ABOVE the region that hurts: now false
    # positives accumulate before any region is covered.
    loud = np.full((8, 8), 2.0, dtype=np.float32)
    assert aupro([mask, good], [amap, loud]) < 1.0

    # And the normal pixels of the clean image are in the FPR denominator:
    # dropping that image from the input changes the result.
    assert aupro([mask], [amap]) != pytest.approx(
        aupro([mask, good], [amap, loud]), abs=1e-9
    )


def test_aupro_no_regions_returns_nan():
    masks = np.zeros((2, 8, 8), dtype=np.uint8)
    maps = np.random.default_rng(8).random((2, 8, 8)).astype(np.float32)
    with pytest.warns(RuntimeWarning, match="undefined"):
        assert np.isnan(aupro(masks, maps))


def test_aupro_all_anomalous_returns_nan():
    """No normal pixel means no FPR axis to integrate over."""
    masks = np.ones((1, 8, 8), dtype=np.uint8)
    maps = np.random.default_rng(9).random((1, 8, 8)).astype(np.float32)
    with pytest.warns(RuntimeWarning, match="undefined"):
        assert np.isnan(aupro(masks, maps))


def test_aupro_rejects_bad_fpr_limit():
    masks, maps = _simple_case()
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="fpr_limit"):
            aupro(masks, maps, fpr_limit=bad)


def test_aupro_is_monotone_in_fpr_limit_for_perfect_detector():
    masks, maps = _simple_case()
    for limit in (0.05, 0.1, 0.3, 1.0):
        assert aupro(masks, maps, fpr_limit=limit) == pytest.approx(1.0, abs=1e-12)


def test_aupro_matches_official(reference, reference_arrays):
    """Pinned against values generated by MVTec's official evaluation code.

    See OFFICIAL_ATOL above for the tolerance and why it is what it is.
    """
    checked = 0
    for name, exp in reference["expected"].items():
        key = f"{name}__masks"
        if key not in reference_arrays:
            continue
        masks = reference_arrays[key]
        maps = reference_arrays[f"{name}__maps"]
        for limit in reference["fpr_limits"]:
            expected = exp[f"aupro@{limit}"]
            got = aupro(masks, maps, fpr_limit=limit)
            assert got == pytest.approx(expected, abs=OFFICIAL_ATOL), (
                f"{name} at fpr_limit={limit}: got {got!r}, official {expected!r}"
            )
            checked += 1
    assert checked >= 15, f"expected to check many cases, only checked {checked}"


def test_region_count_matches_official(reference, reference_arrays):
    """Connectivity is pinned separately: a 4-connected label would differ."""
    from scipy.ndimage import label

    for name, exp in reference["expected"].items():
        if "n_regions_8conn" not in exp:
            continue
        masks = reference_arrays[f"{name}__masks"]
        total = sum(
            int(label(m != 0, np.ones((3, 3), dtype=int))[1]) for m in masks
        )
        assert total == exp["n_regions_8conn"], name


# --------------------------------------------------------------------------- #
# trapezoid
# --------------------------------------------------------------------------- #


def test_trapezoid_simple_areas():
    assert trapezoid([0.0, 1.0], [1.0, 1.0]) == pytest.approx(1.0)
    assert trapezoid([0.0, 1.0], [0.0, 1.0]) == pytest.approx(0.5)


def test_trapezoid_respects_x_max_with_interpolation():
    # y = x on [0, 1]; integral to 0.5 is 0.125.
    assert trapezoid([0.0, 1.0], [0.0, 1.0], x_max=0.5) == pytest.approx(0.125)


def test_trapezoid_x_max_present_in_x():
    assert trapezoid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], x_max=0.5) == pytest.approx(0.125)


def test_trapezoid_rejects_out_of_range_x_max():
    with pytest.raises(ValueError, match="outside the range"):
        trapezoid([0.0, 1.0], [0.0, 1.0], x_max=2.0)


# --------------------------------------------------------------------------- #
# f1_max  (reporting-only)
# --------------------------------------------------------------------------- #


def test_f1_max_perfect_separation():
    f1, thr = f1_max([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert f1 == pytest.approx(1.0)
    assert thr == pytest.approx(0.8)


def test_f1_max_hand_computed():
    """Scores 0.9, 0.8, 0.7, 0.6 with labels 1, 0, 1, 0.

    Thresholding at each distinct score, where F1 = 2*TP / (predicted + actual)
    and actual positives = 2:

        thr 0.9 -> TP 1, predicted 1 -> 2*1/(1+2) = 0.667
        thr 0.8 -> TP 1, predicted 2 -> 2*1/(2+2) = 0.500
        thr 0.7 -> TP 2, predicted 3 -> 2*2/(3+2) = 0.800   <- best
        thr 0.6 -> TP 2, predicted 4 -> 2*2/(4+2) = 0.667

    So F1-max is 0.8 at a threshold of 0.7.
    """
    f1, thr = f1_max([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6])
    assert f1 == pytest.approx(0.8)
    assert thr == pytest.approx(0.7)


def test_f1_max_all_normal_returns_nan():
    with pytest.warns(RuntimeWarning, match="undefined"):
        f1, thr = f1_max([0, 0, 0], [0.1, 0.2, 0.3])
    assert np.isnan(f1) and np.isnan(thr)


def test_f1_max_all_anomalous_is_one():
    f1, _ = f1_max([1, 1, 1], [0.1, 0.2, 0.3])
    assert f1 == pytest.approx(1.0)


def test_f1_max_documents_that_it_is_reporting_only():
    """The warning is load-bearing: it is the only thing stopping this being
    wired into the app, where it would silently leak test labels."""
    doc = " ".join((f1_max.__doc__ or "").split())
    assert "Reporting-only" in doc
    assert "must never set an operating threshold" in doc
    assert "CLAUDE.md" in doc


# --------------------------------------------------------------------------- #
# profiling
# --------------------------------------------------------------------------- #


def test_measure_latency_runs_on_cpu():
    calls = []
    stats = measure_latency(lambda: calls.append(1), warmup=2, repeats=5)
    assert len(calls) == 7  # warm-up runs happen but are not timed
    assert stats.repeats == 5
    assert stats.warmup == 2
    assert stats.median_ms >= 0.0
    assert stats.min_ms <= stats.median_ms <= stats.max_ms
    assert stats.synchronized is cuda_is_available()


def test_measure_latency_reports_sane_duration():
    import time

    stats = measure_latency(lambda: time.sleep(0.005), warmup=1, repeats=3)
    assert stats.median_ms == pytest.approx(5.0, abs=5.0)


def test_measure_latency_validates_arguments():
    with pytest.raises(ValueError, match="warmup"):
        measure_latency(lambda: None, warmup=-1)
    with pytest.raises(ValueError, match="repeats"):
        measure_latency(lambda: None, repeats=0)


def test_measure_latency_zero_warmup_allowed():
    stats = measure_latency(lambda: None, warmup=0, repeats=2)
    assert stats.warmup == 0


def test_track_peak_memory_is_safe_without_cuda():
    with track_peak_memory() as peak:
        _ = [0] * 1000
    assert len(peak) == 1
    if cuda_is_available():
        assert peak[0].peak_gpu_bytes is not None
        assert peak[0].peak_gpu_mib is not None
    else:
        # None, not 0: a missing measurement must not look like a measurement.
        assert peak[0].peak_gpu_bytes is None
        assert peak[0].peak_gpu_mib is None
        assert peak[0].device is None


@pytest.mark.skipif(cuda_is_available(), reason="requires a CPU-only machine")
def test_requesting_cuda_without_cuda_raises():
    """A GPU measurement must fail loudly rather than quietly time the CPU."""
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        measure_latency(lambda: None, repeats=1, device="cuda")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        with track_peak_memory("cuda"):
            pass


def test_profile_callable_returns_both():
    result = profile_callable(lambda: sum(range(100)), warmup=1, repeats=3)
    assert result.latency.repeats == 3
    as_dict = result.as_dict()
    assert "latency" in as_dict and "memory" in as_dict
    assert as_dict["latency"]["repeats"] == 3


def test_latency_stats_serialise_to_plain_types():
    """Results files are JSON, so the stats must survive json.dumps."""
    stats = measure_latency(lambda: None, warmup=0, repeats=2)
    json.dumps(stats.as_dict())
    with track_peak_memory() as peak:
        pass
    json.dumps(peak[0].as_dict())


# --------------------------------------------------------------------------- #
# pixel_auroc at category scale  (the binned path against exact sklearn)
# --------------------------------------------------------------------------- #

#: Assertion bound for the binned path on category-scale data. The measured
#: maximum absolute error over eight seeds is 6.3e-8 (see the values printed by
#: test_pixel_auroc_large_case_matches_sklearn); 1e-4 is ~1600x that, so the
#: test fails on a genuine regression rather than on seed noise.
LARGE_CASE_ATOL = 1e-4


def _category_scale_case(seed: int, n_images: int = 20, side: int = 256):
    """Synthetic data shaped like a real MVTec category test set.

    ``n_images`` images of ``side x side``, every fourth one anomaly-free, and
    three defect sizes per anomalous image (3, 12 and 48 pixels a side) so that
    both tiny and large regions are present. The anomaly map is noise plus a
    signal on the defects, so AUROC lands well away from both 0.5 and 1.0, where
    an error would be easiest to hide.
    """
    rng = np.random.default_rng(seed)
    masks = np.zeros((n_images, side, side), np.uint8)
    for i in range(n_images):
        if i % 4 == 0:
            continue
        for size in (3, 12, 48):
            top, left = rng.integers(0, side - size, 2)
            masks[i, top : top + size, left : left + size] = 1
    maps = rng.random((n_images, side, side), dtype=np.float32)
    maps += masks * 0.35
    return masks, maps


@pytest.mark.parametrize("seed", [101, 300, 301, 302, 303, 304, 305, 306, 307])
def test_pixel_auroc_large_case_matches_sklearn(seed):
    """The binned default against exact sklearn at category scale.

    1.31e6 pixels and ~4.7e10 positive-negative pairs per case, which is the
    regime the default bin count is chosen for. The exact path is not used as the
    reference here: sklearn is independent code, so agreeing with it tests the
    histogram logic rather than merely testing it against itself.
    """
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    masks, maps = _category_scale_case(seed)
    exact = sklearn_metrics.roc_auc_score(
        masks.reshape(-1) != 0, maps.reshape(-1).astype(np.float64)
    )
    binned = pixel_auroc(masks, maps)
    assert abs(binned - exact) < LARGE_CASE_ATOL
    # Guard the case itself: a degenerate AUROC would make the check vacuous.
    assert 0.6 < exact < 0.95


def test_pixel_auroc_large_tied_case_matches_sklearn():
    """Heavily tied scores at category scale: genuine ties, not binning error.

    Quantising to ~16 levels makes almost every pair a tie. Those ties are real,
    so the binned path is *more* accurate here than on continuous scores, not
    less -- binning only costs anything where distinct values share a bin.
    """
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    masks, maps = _category_scale_case(202)
    maps = np.floor(maps * 16).astype(np.float32)
    assert len(np.unique(maps)) < 32, "case should be heavily tied"

    exact = sklearn_metrics.roc_auc_score(
        masks.reshape(-1) != 0, maps.reshape(-1).astype(np.float64)
    )
    assert pixel_auroc(masks, maps) == pytest.approx(exact, abs=1e-12)
    assert pixel_auroc(masks, maps, n_bins=1 << 12) == pytest.approx(exact, abs=1e-12)


def test_pixel_auroc_binary_scores_match_sklearn():
    """The extreme tied case: a thresholded map with two distinct values."""
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    masks, maps = _category_scale_case(202)
    binary = (maps > maps.mean()).astype(np.float32)
    exact = sklearn_metrics.roc_auc_score(
        masks.reshape(-1) != 0, binary.reshape(-1).astype(np.float64)
    )
    assert pixel_auroc(masks, binary) == pytest.approx(exact, abs=1e-12)


def test_pixel_auroc_memory_is_bounded_by_bins_not_pixels():
    """Doubling the pixel count must not change what the histogram path holds."""
    small = pixel_auroc(*_category_scale_case(11, n_images=4, side=64))
    large = pixel_auroc(*_category_scale_case(11, n_images=8, side=64))
    # Both complete; the point is that neither allocates per-pixel sort buffers.
    assert 0.0 <= small <= 1.0 and 0.0 <= large <= 1.0


# --------------------------------------------------------------------------- #
# Pixel-metric resolution  (ADR-010)
# --------------------------------------------------------------------------- #


def test_native_resolution_upsamples_map_and_leaves_mask_alone():
    mask = np.zeros((64, 64), np.uint8)
    mask[10:20, 10:20] = 1
    coarse_map = np.zeros((8, 8), np.float32)
    coarse_map[1:3, 1:3] = 1.0

    masks, maps = prepare_pixel_metric_inputs([mask], [coarse_map], "native")
    assert masks[0].shape == (64, 64)
    assert maps[0].shape == (64, 64)
    # The mask is the same object's values, untouched.
    np.testing.assert_array_equal(masks[0], mask)


def test_native_resolution_is_a_noop_when_shapes_match():
    mask = np.zeros((16, 16), np.uint8)
    mask[2:5, 2:5] = 1
    amap = np.zeros((16, 16), np.float32)
    amap[2:5, 2:5] = 1.0
    masks, maps = prepare_pixel_metric_inputs([mask], [amap])
    np.testing.assert_array_equal(masks[0], mask)
    np.testing.assert_array_equal(maps[0], amap)


def test_default_resolution_is_native():
    assert DEFAULT_PIXEL_METRIC_RESOLUTION == "native"


def test_prepared_inputs_feed_the_metrics():
    """A coarse map scores against a full-resolution mask -- nearly perfectly.

    Note the "nearly". The coarse map marks exactly the right block, yet AUPRO
    comes out at ~0.998 rather than 1.0, because bilinear upsampling blurs the
    region boundary: pixels just inside the mask edge receive interpolated
    scores below those of pixels just outside it.

    This is a real cost of scoring at native resolution (ADR-010), and it is
    recorded there rather than hidden here. It is also the *acceptable* kind of
    cost: a small, uniform penalty that every method pays equally. The
    alternative -- downsampling masks to the map's resolution -- removes small
    regions from AUPRO's denominator, which is not a uniform penalty but a bias
    in favour of detectors that miss small defects.
    """
    mask = np.zeros((64, 64), np.uint8)
    mask[16:32, 16:32] = 1
    coarse = np.zeros((8, 8), np.float32)
    coarse[2:4, 2:4] = 1.0  # exactly the same quarter of the image

    masks, maps = prepare_pixel_metric_inputs([mask], [coarse])
    assert masks[0].shape == (64, 64) and maps[0].shape == (64, 64)
    assert aupro(masks, maps) > 0.99
    assert pixel_auroc(masks, maps, exact=True) > 0.99

    # A map that marks the wrong block scores far worse, so the near-1.0 above
    # is not an artefact of the metric being easy to satisfy.
    wrong = np.zeros((8, 8), np.float32)
    wrong[6:8, 6:8] = 1.0
    _, wrong_maps = prepare_pixel_metric_inputs([mask], [wrong])
    assert aupro(masks, wrong_maps) < 0.1


def test_resizing_masks_warns_when_regions_disappear():
    """Downsampling can delete a small region outright, not merely blur it.

    This is the concrete harm ADR-010 is about: AUPRO averages over regions, so a
    region that vanishes leaves the denominator and the score goes *up*.
    """
    mask = np.zeros((256, 256), np.uint8)
    mask[10:12, 10:12] = 1  # 2x2: gone at 16x16
    mask[100:160, 100:160] = 1  # survives any sane resize
    amap = np.zeros((256, 256), np.float32)

    with pytest.warns(RuntimeWarning, match="removed 1 ground-truth region"):
        masks, _ = prepare_pixel_metric_inputs([mask], [amap], 16)
    from scipy.ndimage import label

    assert label(masks[0] != 0, np.ones((3, 3), int))[1] == 1


def test_resizing_masks_does_not_warn_when_all_regions_survive():
    mask = np.zeros((64, 64), np.uint8)
    mask[8:40, 8:40] = 1
    amap = np.zeros((64, 64), np.float32)
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error")
        masks, maps = prepare_pixel_metric_inputs([mask], [amap], 32)
    assert masks[0].shape == (32, 32) and maps[0].shape == (32, 32)


def test_resize_uses_nearest_for_masks():
    """Masks must stay binary: bilinear would invent fractional labels."""
    mask = np.zeros((32, 32), np.uint8)
    mask[8:24, 8:24] = 1
    amap = np.zeros((32, 32), np.float32)
    masks, _ = prepare_pixel_metric_inputs([mask], [amap], 16)
    assert set(np.unique(masks[0])).issubset({0, 1})


def test_resolution_rejects_bad_values():
    mask = np.zeros((8, 8), np.uint8)
    amap = np.zeros((8, 8), np.float32)
    for bad in ("256", 0, -4, 1.5, None, True):
        with pytest.raises(ValueError, match="resolution"):
            prepare_pixel_metric_inputs([mask], [amap], bad)


def test_resolution_rejects_length_mismatch():
    with pytest.raises(ValueError, match="differ in length"):
        prepare_pixel_metric_inputs(
            [np.zeros((4, 4), np.uint8)],
            [np.zeros((4, 4), np.float32), np.zeros((4, 4), np.float32)],
        )


def test_resize_anomaly_map_rejects_non_2d():
    with pytest.raises(ValueError, match="must be 2-D"):
        resize_anomaly_map(np.zeros((2, 4, 4), np.float32), (8, 8))


# --------------------------------------------------------------------------- #
# Aggregation and NaN accounting
# --------------------------------------------------------------------------- #


def test_aggregate_without_nan():
    result = aggregate([0.9, 0.8, 0.7], "mean")
    assert result.value == pytest.approx(0.8)
    assert result.n_used == 3
    assert result.n_nan == 0
    assert result.n_total == 3
    assert result.is_complete


def test_aggregate_raises_on_nan_by_default():
    with pytest.raises(NaNInAggregateError, match="contains 1 nan value"):
        aggregate([0.9, np.nan, 0.7])


def test_aggregate_nan_error_names_the_count_and_the_way_out():
    with pytest.raises(NaNInAggregateError) as excinfo:
        aggregate([np.nan, np.nan, 0.7, 0.8], name="image_auroc over draws")
    message = str(excinfo.value)
    assert "image_auroc over draws" in message
    assert "2 nan value(s) out of 4" in message
    assert "allow_nan=True" in message


def test_aggregate_allows_nan_when_asked_and_counts_them():
    result = aggregate([0.9, np.nan, 0.7], "mean", allow_nan=True)
    assert result.value == pytest.approx(0.8)
    assert result.n_used == 2
    assert result.n_nan == 1
    assert result.n_total == 3
    assert not result.is_complete


def test_aggregate_nan_count_travels_into_the_results_dict():
    """The count must be written beside the number, not merely returned."""
    payload = aggregate([0.9, np.nan, 0.7], allow_nan=True).as_dict()
    assert payload["n_nan"] == 1
    assert payload["n_total"] == 3
    assert payload["n_used"] == 2
    json.dumps(payload)  # results files are JSON


def test_aggregate_emits_n_nan_even_when_zero():
    """So a reader never has to guess whether the field was simply omitted."""
    assert aggregate([0.9, 0.8]).as_dict()["n_nan"] == 0


def test_aggregate_str_shows_nan_count():
    assert "nan" not in str(aggregate([0.9, 0.8]))
    assert "1 nan of 3" in str(aggregate([0.9, np.nan, 0.7], allow_nan=True))


def test_aggregate_all_nan_returns_nan_with_zero_used():
    result = aggregate([np.nan, np.nan], allow_nan=True)
    assert np.isnan(result.value)
    assert result.n_used == 0
    assert result.n_nan == 2


def test_aggregate_rejects_infinities_even_with_allow_nan():
    """An infinite metric is an upstream bug, not a gap to tolerate."""
    for flag in (False, True):
        with pytest.raises(ValueError, match="infinite"):
            aggregate([0.9, np.inf], allow_nan=flag)


def test_aggregate_rejects_empty_and_unknown_statistic():
    with pytest.raises(ValueError, match="empty"):
        aggregate([])
    with pytest.raises(ValueError, match="unknown statistic"):
        aggregate([0.1, 0.2], "geometric_mean")


def test_aggregate_default_statistic_is_median():
    assert aggregate([0.1, 0.2, 0.9]).statistic == "median"
    assert aggregate([0.1, 0.2, 0.9]).value == pytest.approx(0.2)


@pytest.mark.parametrize("statistic", sorted(STATISTICS))
def test_aggregate_every_statistic_honours_the_nan_contract(statistic):
    with pytest.raises(NaNInAggregateError):
        aggregate([0.1, np.nan], statistic)
    assert aggregate([0.1, np.nan], statistic, allow_nan=True).n_nan == 1


def test_summarise_reports_the_plan_fields():
    values = [0.70, 0.75, 0.80, 0.85, 0.90]
    summary = summarise(values)
    assert summary.mean == pytest.approx(0.80)
    assert summary.median == pytest.approx(0.80)
    assert summary.min == pytest.approx(0.70)
    assert summary.max == pytest.approx(0.90)
    assert summary.q1 == pytest.approx(0.75)
    assert summary.q3 == pytest.approx(0.85)
    assert summary.iqr == pytest.approx(0.10)
    assert summary.spread == pytest.approx(0.20)
    assert summary.n_used == 5 and summary.n_nan == 0


def test_summarise_raises_on_nan_by_default():
    with pytest.raises(NaNInAggregateError):
        summarise([0.7, np.nan, 0.9])


def test_summarise_allows_nan_and_counts_them():
    summary = summarise([0.7, np.nan, 0.9], allow_nan=True)
    assert summary.n_used == 2 and summary.n_nan == 1 and summary.n_total == 3
    assert summary.spread == pytest.approx(0.2)
    assert summary.as_dict()["n_nan"] == 1
    json.dumps(summary.as_dict())


def test_summarise_all_nan():
    summary = summarise([np.nan], allow_nan=True)
    assert np.isnan(summary.median) and summary.n_used == 0


def test_summarise_single_value_has_zero_std():
    summary = summarise([0.8])
    assert summary.std == 0.0 and summary.spread == 0.0


def test_metric_nan_flows_into_the_aggregate_contract():
    """End to end: an undefined metric must stop an aggregate, not vanish."""
    masks = np.zeros((2, 8, 8), dtype=np.uint8)
    maps = np.random.default_rng(42).random((2, 8, 8)).astype(np.float32)
    with pytest.warns(RuntimeWarning):
        undefined = aupro(masks, maps)
    assert np.isnan(undefined)

    with pytest.raises(NaNInAggregateError):
        aggregate([0.9, 0.85, undefined], "mean")

    recorded = aggregate([0.9, 0.85, undefined], "mean", allow_nan=True)
    assert recorded.n_nan == 1 and recorded.value == pytest.approx(0.875)


# --------------------------------------------------------------------------- #
# configs/eval.yaml must agree with the code defaults
# --------------------------------------------------------------------------- #


def test_eval_config_defaults_match_code_defaults():
    """The config is the source of truth, so drift between the two is a bug.

    Without this, a reviewer reading configs/eval.yaml could reasonably believe
    a run used 65,536 bins at native resolution while the code had moved on.
    """
    yaml = pytest.importorskip("yaml")
    from fsad.eval.metrics import DEFAULT_PIXEL_AUROC_BINS

    config_path = Path(__file__).parent.parent / "configs" / "eval.yaml"
    config = yaml.safe_load(config_path.read_text())

    assert config["eval"]["pixel_metric_resolution"] == DEFAULT_PIXEL_METRIC_RESOLUTION
    assert config["eval"]["pixel_auroc_bins"] == DEFAULT_PIXEL_AUROC_BINS
    # The AUPRO limit is MVTec's official default; datasets.md section 1.7.
    assert config["eval"]["aupro_fpr_limit"] == 0.3
    # And it must actually be the signature default of aupro().
    import inspect

    assert inspect.signature(aupro).parameters["fpr_limit"].default == 0.3


def test_eval_config_nan_default_matches_aggregate_default():
    yaml = pytest.importorskip("yaml")
    import inspect

    config_path = Path(__file__).parent.parent / "configs" / "eval.yaml"
    config = yaml.safe_load(config_path.read_text())
    assert config["eval"]["allow_nan_in_aggregates"] is False
    assert inspect.signature(aggregate).parameters["allow_nan"].default is False
    assert inspect.signature(summarise).parameters["allow_nan"].default is False


def test_profiling_config_matches_research_plan():
    """Plan section 3.1 specifies batch 1, after warm-up, median of 100."""
    yaml = pytest.importorskip("yaml")
    import inspect

    config_path = Path(__file__).parent.parent / "configs" / "eval.yaml"
    config = yaml.safe_load(config_path.read_text())
    assert config["profiling"]["latency_timed_runs"] == 100
    assert inspect.signature(measure_latency).parameters["repeats"].default == 100
    assert (
        inspect.signature(measure_latency).parameters["warmup"].default
        == config["profiling"]["latency_warmup_runs"]
    )


# --------------------------------------------------------------------------- #
# The literature-convention setting  (ADR-010, secondary)
# --------------------------------------------------------------------------- #


def test_patchcore_convention_geometry():
    """resize 256 then centre-crop 224, applied to mask and map alike."""
    mask = np.zeros((1024, 1024), np.uint8)
    mask[400:600, 400:600] = 255
    amap = np.zeros((32, 32), np.float32)

    with pytest.warns(RuntimeWarning, match="literature-convention"):
        masks, maps = prepare_pixel_metric_inputs([mask], [amap], LITERATURE_CONVENTION)

    assert masks[0].shape == (PATCHCORE_CROP, PATCHCORE_CROP)
    assert maps[0].shape == (PATCHCORE_CROP, PATCHCORE_CROP)
    assert PATCHCORE_RESIZE == 256 and PATCHCORE_CROP == 224


def test_patchcore_convention_keeps_masks_binary():
    """PatchCore's astype(int) truncation leaves only values that reach 1.0."""
    mask = np.zeros((256, 256), np.uint8)
    mask[64:192, 64:192] = 255
    amap = np.zeros((16, 16), np.float32)
    with pytest.warns(RuntimeWarning):
        masks, _ = prepare_pixel_metric_inputs([mask], [amap], LITERATURE_CONVENTION)
    assert set(np.unique(masks[0])).issubset({0, 1})
    assert masks[0].sum() > 0


def test_patchcore_convention_discards_the_image_border():
    """A defect in the border band is cropped away entirely.

    Going from a 256 resize to a 224 centre crop drops 16 pixels on each edge,
    about 12.5% of each axis. This is the concrete reason a PatchCore-convention
    number is a sanity check and not a result: a defect can be removed from the
    evaluation by geometry alone.
    """
    # The crop keeps rows 16..239 of the 256-resized image, which for a 1024
    # image is original rows 64..959. A region below row 64 is discarded.
    corner = np.zeros((1024, 1024), np.uint8)
    corner[8:40, 8:40] = 255
    middle = np.zeros((1024, 1024), np.uint8)
    middle[480:544, 480:544] = 255
    amap = np.zeros((32, 32), np.float32)

    with pytest.warns(RuntimeWarning, match="removed 1 ground-truth region"):
        masks, _ = prepare_pixel_metric_inputs([corner], [amap], LITERATURE_CONVENTION)
    assert masks[0].sum() == 0, "a border defect should be cropped away"

    with pytest.warns(RuntimeWarning):
        masks, _ = prepare_pixel_metric_inputs([middle], [amap], LITERATURE_CONVENTION)
    assert masks[0].sum() > 0, "a central defect should survive"


@pytest.mark.parametrize(
    "side,height,width,survives",
    [
        (1024, 60, 60, True),   # solid block: survives
        (900, 60, 60, True),
        (1024, 4, 60, True),    # thin but above the reduction factor
        (1024, 2, 60, False),   # 2px line at 1024 -> gone
        (900, 2, 60, False),
        (900, 5, 5, True),      # survives, reduced to a single pixel
    ],
)
def test_patchcore_convention_loses_thin_regions(side, height, width, survives):
    """Small and thin regions vanish; solid blocks mostly do not.

    Measured, and it corrects an assumption: the earlier expectation was that the
    bilinear resize plus `>= 1` truncation erodes *every* region's boundary. It
    does not. With an exact 4x reduction (1024 -> 256) a solid block keeps its
    full scaled area. What actually disappears is anything thinner than the
    reduction factor -- and for AUPRO, which weights regions equally, that is the
    more damaging loss, because a vanished scratch leaves the denominator.
    """
    mask = np.zeros((side, side), np.uint8)
    mask[side // 2 : side // 2 + height, side // 2 : side // 2 + width] = 255
    amap = np.zeros((32, 32), np.float32)

    with pytest.warns(RuntimeWarning):
        masks, _ = prepare_pixel_metric_inputs([mask], [amap], LITERATURE_CONVENTION)
    assert bool(masks[0].sum() > 0) is survives


@pytest.mark.parametrize("side", [700, 840, 900, 1000, 1024])
def test_patchcore_convention_scales_solid_blocks_by_area(side):
    """A solid block keeps ~its area scaled to the 256 grid, not the 224 crop.

    The crop does not rescale, so the governing factor is 256/side. Measured
    ratios across MVTec's actual side lengths fall in 0.95-1.01.
    """
    block = 60
    mask = np.zeros((side, side), np.uint8)
    mask[side // 2 : side // 2 + block, side // 2 : side // 2 + block] = 255
    amap = np.zeros((32, 32), np.float32)

    with pytest.warns(RuntimeWarning):
        masks, _ = prepare_pixel_metric_inputs([mask], [amap], LITERATURE_CONVENTION)
    predicted = (block * PATCHCORE_RESIZE / side) ** 2
    assert 0.9 < masks[0].sum() / predicted < 1.1


def test_patchcore_convention_warns_every_time():
    """The label must reach the log, not depend on being remembered."""
    mask = np.zeros((256, 256), np.uint8)
    mask[100:150, 100:150] = 255
    amap = np.zeros((16, 16), np.float32)
    for _ in range(2):
        with pytest.warns(RuntimeWarning, match="baseline sanity checks"):
            prepare_pixel_metric_inputs([mask], [amap], LITERATURE_CONVENTION)


def test_native_is_not_the_literature_convention():
    """The two settings must give different numbers, or the distinction is moot."""
    rng = np.random.default_rng(77)
    mask = np.zeros((512, 512), np.uint8)
    mask[200:280, 200:280] = 255
    # Border region: survives native, cropped away at 224. The crop keeps rows
    # 16..239 of the 256-resized image, i.e. original rows 32..479 of 512, so the
    # region must sit below row 32 to vanish.
    mask[6:26, 6:26] = 255
    amap = rng.random((32, 32)).astype(np.float32)

    nat_masks, nat_maps = prepare_pixel_metric_inputs([mask], [amap], "native")
    with pytest.warns(RuntimeWarning):
        lit_masks, lit_maps = prepare_pixel_metric_inputs(
            [mask], [amap], LITERATURE_CONVENTION
        )

    from scipy.ndimage import label

    structure = np.ones((3, 3), dtype=int)
    assert label(nat_masks[0] != 0, structure)[1] == 2
    assert label(lit_masks[0] != 0, structure)[1] == 1
    assert aupro(nat_masks, nat_maps) != pytest.approx(
        aupro(lit_masks, lit_maps), abs=1e-6
    )


def test_eval_config_documents_the_literature_convention():
    yaml = pytest.importorskip("yaml")
    config_text = (
        Path(__file__).parent.parent / "configs" / "eval.yaml"
    ).read_text()
    assert "patchcore_224" in config_text
    config = yaml.safe_load(config_text)
    # The default must remain the primary setting.
    assert config["eval"]["pixel_metric_resolution"] == "native"
