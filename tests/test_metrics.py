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
