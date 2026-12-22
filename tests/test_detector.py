"""Patch-kNN detector: AnomalyDINO's conventions, cited in fsad.models.patch_knn."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from fsad.models.patch_knn import DetectorConfig, PatchKNNDetector, mean_top1p

CFG = DetectorConfig(metric="cosine", k_neighbors=1, image_score="mean_top1p", smoothing_sigma=4.0,
                     masking=False, query_chunk=64, bank_chunk=128, compute_dtype="float32", refine=8)


def _bank(n=200, d=16, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32))


def test_mean_top1p_matches_anomalydino():
    """post_eval.py:306-310: mean of the top int(0.01 N), or the max if that is 0."""
    d = np.arange(1024, dtype=np.float64)
    assert mean_top1p(d) == np.mean(np.arange(1014, 1024))         # int(10.24) = 10 values
    assert mean_top1p(np.array([0.1, 0.9, 0.5])) == 0.9            # int(0.03) = 0 -> max
    rng = np.random.default_rng(1)
    x = rng.random(2304)                                            # 672 px ViT: 48 x 48 grid
    assert mean_top1p(x) == pytest.approx(np.mean(sorted(x, reverse=True)[:23]), abs=0)


def test_support_patches_score_zero():
    bank = _bank()
    det = PatchKNNDetector(CFG).fit([bank[:100], bank[100:]])
    d = det.patch_distances(bank[50:60], None)
    np.testing.assert_allclose(d, 0.0, atol=1e-12)


def test_cosine_distance_is_scale_invariant_and_sqeuclidean_is_not():
    bank = _bank()
    q = bank[:5] * 3.0
    cos = PatchKNNDetector(CFG).fit([bank]).patch_distances(q, None)
    l2 = PatchKNNDetector(replace(CFG, metric="sqeuclidean")).fit([bank]).patch_distances(q, None)
    np.testing.assert_allclose(cos, 0.0, atol=1e-12)
    np.testing.assert_allclose(l2, 4.0 * (bank[:5].double() ** 2).sum(1).numpy(), rtol=1e-6)


def test_k_neighbors_average():
    bank = torch.tensor([[1.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
    det = PatchKNNDetector(replace(CFG, metric="euclidean", k_neighbors=2)).fit([bank])
    np.testing.assert_allclose(det.patch_distances(torch.zeros(1, 2), None), [1.5])


def test_masked_patches_get_zero_and_still_count():
    """detection.py:179-180 and :187: background distance 0, included in the score."""
    bank = _bank()
    q = _bank(n=100, seed=9)
    mask = np.zeros(100, bool)
    mask[:30] = True
    det = PatchKNNDetector(replace(CFG, masking=True)).fit([bank])
    d = det.patch_distances(q, mask)
    assert (d[30:] == 0).all() and (d[:30] > 0).all()
    unmasked = PatchKNNDetector(CFG).fit([bank]).patch_distances(q, None)
    np.testing.assert_allclose(d[:30], unmasked[:30], rtol=0, atol=0)
    assert det.image_score(d) == mean_top1p(d)                     # N = 100 -> top 1


def test_masking_requires_a_mask_of_the_right_shape():
    det = PatchKNNDetector(replace(CFG, masking=True)).fit([_bank()])
    with pytest.raises(ValueError, match="no foreground mask"):
        det.patch_distances(_bank(10), None)
    with pytest.raises(ValueError, match="mask shape"):
        det.patch_distances(_bank(10), np.ones(9, bool))


def test_all_background_scores_zero():
    det = PatchKNNDetector(replace(CFG, masking=True)).fit([_bank()])
    assert (det.patch_distances(_bank(10), np.zeros(10, bool)) == 0).all()


def test_max_image_score():
    det = PatchKNNDetector(replace(CFG, image_score="max"))
    assert det.image_score(np.array([0.2, 0.7, 0.1])) == 0.7


def test_upsampling_matches_anomalydino_cv2_resize():
    """utils.py:56 upsamples with cv2.resize(INTER_LINEAR); we use torch bilinear
    (align_corners=False). On float maps the two agree to float32 rounding."""
    import cv2

    from fsad.eval.resolution import resize_anomaly_map

    rng = np.random.default_rng(3)
    for grid, native in [((32, 32), (900, 900)), ((32, 46), (700, 1000)), ((7, 5), (64, 48))]:
        g = rng.random(grid).astype(np.float32)
        ours = resize_anomaly_map(g, native)
        theirs = cv2.resize(g, (native[1], native[0]), interpolation=cv2.INTER_LINEAR)
        np.testing.assert_allclose(ours, theirs, atol=1e-5)


def test_anomaly_map_is_native_and_smoothed_like_anomalydino():
    """utils.py:53-58: upsample to the image shape, then gaussian_filter(sigma=4)."""
    from scipy.ndimage import gaussian_filter

    from fsad.eval.resolution import resize_anomaly_map

    g = np.random.default_rng(4).random((8, 8))
    det = PatchKNNDetector(CFG)
    amap = det.anomaly_map(g, (100, 120))
    assert amap.shape == (100, 120)
    expected = gaussian_filter(resize_anomaly_map(g.astype(np.float32), (100, 120)), sigma=4.0)
    np.testing.assert_array_equal(amap, expected)
    raw = PatchKNNDetector(replace(CFG, smoothing_sigma=0)).anomaly_map(g, (100, 120))
    assert not np.array_equal(raw, amap)


def test_score_returns_all_three():
    bank = _bank(n=300, d=8)
    det = PatchKNNDetector(CFG).fit([bank])
    q = _bank(n=12, d=8, seed=5)
    s, grid_map, amap = det.score(q, (3, 4), None, (30, 40))
    assert grid_map.shape == (3, 4) and amap.shape == (30, 40)
    assert s == mean_top1p(grid_map)


@pytest.mark.parametrize(
    "change",
    [{"metric": "manhattan"}, {"image_score": "mean"}, {"k_neighbors": 0},
     {"smoothing_sigma": -1.0}, {"compute_dtype": "float16"}],
)
def test_config_validation(change):
    with pytest.raises(ValueError):
        replace(CFG, **change)


def test_fit_errors():
    with pytest.raises(ValueError, match="at least one"):
        PatchKNNDetector(CFG).fit([])
    with pytest.raises(ValueError, match="dimension"):
        PatchKNNDetector(CFG).fit([_bank(d=4), _bank(d=5)])
    with pytest.raises(ValueError, match="memory bank size"):
        PatchKNNDetector(replace(CFG, k_neighbors=5)).fit([_bank(n=3)])
    with pytest.raises(RuntimeError, match="fit"):
        PatchKNNDetector(CFG).patch_distances(_bank(2), None)


# ------------------------------------------------------------ conventions

from fsad.models.patch_knn import CONVENTIONS, check_convention  # noqa: E402


def test_anomalydino_convention_accepts_its_fields_with_or_without_masking_and_rotation():
    for masking in (False, True):
        for rotation in (False, True):
            check_convention("anomalydino", replace(CFG, masking=masking), rotation=rotation)


def test_patchcore_convention():
    pc = replace(CFG, metric="sqeuclidean", image_score="max")
    check_convention("patchcore", pc, rotation=False)
    with pytest.raises(ValueError, match="masking"):
        check_convention("patchcore", replace(pc, masking=True), rotation=False)
    with pytest.raises(ValueError, match="rotation"):
        check_convention("patchcore", pc, rotation=True)


def test_convention_contradictions_are_refused():
    with pytest.raises(ValueError, match="image_score='max'"):
        check_convention("anomalydino", replace(CFG, image_score="max"), rotation=False)
    with pytest.raises(ValueError, match="smoothing_sigma"):
        check_convention("anomalydino", replace(CFG, smoothing_sigma=2.0), rotation=False)
    with pytest.raises(ValueError, match="convention must be one of"):
        check_convention("faiss", CFG, rotation=False)
    check_convention("custom", replace(CFG, k_neighbors=3, image_score="max"), rotation=True)
    assert set(CONVENTIONS) == {"anomalydino", "patchcore", "custom"}


def test_from_mapping_takes_the_resolved_masking():
    m = {"metric": "cosine", "k_neighbors": 1, "image_score": "mean_top1p", "smoothing_sigma": 4,
         "masking": "anomalydino_table",
         "knn": {"query_chunk": 8, "bank_chunk": 8, "compute_dtype": "float32", "refine": 2}}
    assert DetectorConfig.from_mapping(m, masking=True).masking is True
    assert DetectorConfig.from_mapping(m, masking=False).masking is False
