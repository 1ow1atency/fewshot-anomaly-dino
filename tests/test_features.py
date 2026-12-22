"""Backbones, PatchCore aggregation, DINOv2 masking, and the feature cache.

No network: WideResNet is built with random weights, DINOv2 is exercised through
a stand-in with the same API, and the PatchCore check runs against a committed
fixture generated from the official code. One test loads the real pinned DINOv2
from torch hub and runs only when FSAD_NETWORK_TESTS=1.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from fsad.data.mvtec import MVTecAD
from fsad.data.preprocess import IMAGENET_MEAN, IMAGENET_STD, PreprocessConfig
from fsad.features import backbones
from fsad.features.backbones import (
    DINOV2_HUB_COMMIT,
    WEIGHTS,
    DINOv2Extractor,
    FeatureExtractor,
    WeightsError,
    WideResNetExtractor,
    load_extractor,
)
from fsad.features.cache import (
    CacheProvenanceError,
    StaleCacheError,
    build_or_load,
    cache_fingerprint,
)
from fsad.features.masking import MaskingConfig, dinov2_foreground_mask
from fsad.features.patchcore import patchcore_aggregate
from fsad.utils.provenance import repo_root

FIXTURE = repo_root() / "tests" / "fixtures" / "patchcore_reference"
WRN_OPTS = dict(layers=("layer2", "layer3"), patchsize=3,
                pretrain_embed_dimension=1024, target_embed_dimension=1024)
MASKING = MaskingConfig(threshold=10.0, kernel_size=3, border=0.2, center_keep_fraction=0.35, pca_solver="full", pca_random_state=None)
CLEAN = {"git_commit": "c" * 40, "git_dirty": False, "exploratory": False}
EXPLORATORY = {"git_commit": "d" * 40, "git_dirty": True, "exploratory": True}


# ------------------------------------------------------------ PatchCore

def test_patchcore_aggregation_matches_official_code():
    """Official PatchCore._embed (fcaa92f), run unmodified by
    scripts/gen_patchcore_reference.py. Measured max abs difference when this
    test was written: 0.0 (bitwise identical). The tolerance allows only
    float32 rounding from a different BLAS or torch build."""
    meta = json.loads(FIXTURE.with_suffix(".json").read_text())
    assert meta["source_commit"] == "fcaa92f124fb1ad74a7acf56726decd4b27cbcad"
    data = np.load(FIXTURE.with_suffix(".npz"))
    for name, case in meta["cases"].items():
        out, grid = patchcore_aggregate(
            [torch.from_numpy(data[f"{name}__layer2"]), torch.from_numpy(data[f"{name}__layer3"])],
            patchsize=case["patchsize"],
            pretrain_embed_dimension=case["pretrain_embed_dimension"],
            target_embed_dimension=case["target_embed_dimension"],
        )
        assert list(grid) == case["patch_shapes"][0]
        np.testing.assert_allclose(out.numpy(), data[f"{name}__output"], rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------- WideResNet

@pytest.fixture(scope="module")
def wrn():
    torch.manual_seed(0)
    return WideResNetExtractor.from_torchvision(pretrained=False, **WRN_OPTS)


def test_wrn_layer_outputs_are_torchvision_layers(wrn):
    x = torch.randn(1, 3, 64, 64)
    m = wrn.model
    with torch.inference_mode():
        h = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        l2 = m.layer2(m.layer1(h))
        l3 = m.layer3(l2)
        got = wrn.layer_outputs(x)
    assert len(got) == 2
    assert torch.equal(got[0], l2) and torch.equal(got[1], l3)


def test_wrn_features_shape_and_aggregation(wrn):
    x = torch.randn(2, 3, 64, 96)
    out = wrn(x)
    assert out.shape == (2, 8, 12, 1024) and out.dtype == torch.float32
    with torch.inference_mode():
        ref, grid = patchcore_aggregate(wrn.layer_outputs(x), patchsize=3,
                                        pretrain_embed_dimension=1024, target_embed_dimension=1024)
    assert grid == (8, 12)
    assert torch.equal(out.reshape(-1, 1024), ref)
    assert wrn.weights_sha256 is None and wrn.patch_multiple == 8


def test_wrn_rejects_bad_input_and_layers(wrn):
    with pytest.raises(ValueError, match="divisible"):
        wrn(torch.randn(1, 3, 60, 64))
    with pytest.raises(ValueError, match="ordered subset"):
        WideResNetExtractor(wrn.model, None, layers=("layer3", "layer2"), patchsize=3,
                            pretrain_embed_dimension=8, target_embed_dimension=8)


def test_wrn_uses_v1_weights_as_patchcore_does():
    from torchvision.models import Wide_ResNet50_2_Weights
    assert Wide_ResNet50_2_Weights.IMAGENET1K_V1.url.endswith(WEIGHTS["wide_resnet50_2"].file)


# -------------------------------------------------------------- DINOv2

class FakeViT(torch.nn.Module):
    """DINOv2's API surface: patch_size, embed_dim, get_intermediate_layers."""

    patch_size = 14

    def __init__(self, dim: int = 6) -> None:
        super().__init__()
        self.embed_dim = dim
        self.proj = torch.nn.Conv2d(3, dim, 14, 14)

    def get_intermediate_layers(self, x, n=1, reshape=False, return_class_token=False, norm=True):
        tokens = self.proj(x).flatten(2).transpose(1, 2)        # (B, N, D), raster order
        return (tokens,)


def test_dinov2_extractor_reshapes_in_raster_order():
    model = FakeViT()
    ext = DINOv2Extractor("dinov2_vits14", model, None)
    x = torch.randn(2, 3, 28, 42)
    out = ext(x)
    assert out.shape == (2, 2, 3, 6)
    with torch.inference_mode():
        direct = model.proj(x)                                  # (B, D, h, w)
    assert torch.equal(out, direct.permute(0, 2, 3, 1))
    with pytest.raises(ValueError, match="divisible by 14"):
        ext(torch.randn(1, 3, 30, 28))


def test_hub_load_is_pinned(monkeypatch):
    calls = {}

    def fake_load(repo, name, **kw):
        calls.update(repo=repo, name=name, **kw)
        return FakeViT()

    monkeypatch.setattr(torch.hub, "load", fake_load)
    ext = load_extractor("dinov2_vits14", pretrained=False)
    assert calls["repo"] == f"facebookresearch/dinov2:{DINOV2_HUB_COMMIT}"
    assert calls["pretrained"] is False and ext.weights_sha256 is None
    with pytest.raises(ValueError, match="no backbone options"):
        load_extractor("dinov2_vits14", pretrained=False, options={"layers": [1]})
    with pytest.raises(ValueError, match="unknown backbone"):
        load_extractor("resnet18", pretrained=False)


def test_weights_checksum_is_enforced(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    with pytest.raises(WeightsError, match="expected downloaded weights"):
        backbones._verify_weights("dinov2_vits14")
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / WEIGHTS["dinov2_vits14"].file).write_bytes(b"not the weights")
    with pytest.raises(WeightsError, match="SHA-256"):
        backbones._verify_weights("dinov2_vits14")


@pytest.mark.skipif(os.environ.get("FSAD_NETWORK_TESTS") != "1",
                    reason="set FSAD_NETWORK_TESTS=1 to download/load the real pinned weights")
@pytest.mark.parametrize("name,dim", [("dinov2_vits14", 384), ("dinov2_vitb14", 768)])
def test_real_dinov2_from_pinned_hub(name, dim):
    ext = load_extractor(name, pretrained=True)
    assert ext.weights_sha256 == WEIGHTS[name].sha256
    out = ext(torch.randn(1, 3, 448, 448))
    assert out.shape == (1, 32, 32, dim)


# ------------------------------------------------------------- masking

def _tokens_with_foreground(h, w, fg, scale=40.0, seed=0):
    """Tokens whose first principal component separates the `fg` patches."""
    rng = np.random.default_rng(seed)
    t = rng.standard_normal((h * w, 16)).astype(np.float32) * 0.5
    direction = np.zeros(16, np.float32)
    direction[0] = 1.0
    t += np.where(fg.reshape(-1, 1), scale, -scale) * direction
    return t


def test_mask_keeps_centred_foreground():
    fg = np.zeros((10, 10), bool)
    fg[3:7, 3:7] = True
    mask = dinov2_foreground_mask(_tokens_with_foreground(10, 10, fg), (10, 10), MASKING).reshape(10, 10)
    assert mask[3:7, 3:7].all()
    assert not mask[0].any() and not mask[-1].any()


def test_mask_sign_flip_heuristic():
    """Whatever sign the PCA picks, a centred object ends up kept."""
    fg = np.zeros((10, 10), bool)
    fg[2:8, 2:8] = True
    for t in (_tokens_with_foreground(10, 10, fg), _tokens_with_foreground(10, 10, ~fg)):
        mask = dinov2_foreground_mask(t, (10, 10), MASKING).reshape(10, 10)
        assert mask[4:6, 4:6].all()


def test_mask_morphology_runs_along_raster_order_only():
    """AnomalyDINO dilates the flattened (N, 1) mask (backbones.py:172-174), so a
    lone kept patch grows into its raster neighbours (left and right in its row)
    but never into the rows above or below."""
    t = np.zeros((25, 4), np.float32)
    t[12, 0] = 40.0                               # grid (5, 5): row 2, col 2
    cfg = MaskingConfig(threshold=10.0, kernel_size=3, border=0.2, center_keep_fraction=0.0, pca_solver="full", pca_random_state=None)
    mask = dinov2_foreground_mask(t, (5, 5), cfg).reshape(5, 5)
    assert mask[2, 1:4].all() and mask.sum() == 3
    assert not mask[1].any() and not mask[3].any()


def test_mask_dilation_wraps_across_row_ends():
    t = np.zeros((25, 4), np.float32)
    t[9, 0] = 40.0                                # row 1, last column
    # border=0: the whole grid is the "centre", so the flip heuristic, which
    # would otherwise see an empty central crop and flip, does not fire.
    cfg = MaskingConfig(threshold=10.0, kernel_size=3, border=0.0, center_keep_fraction=0.0, pca_solver="full", pca_random_state=None)
    mask = dinov2_foreground_mask(t, (5, 5), cfg).reshape(5, 5)
    assert mask[1, 3] and mask[1, 4] and mask[2, 0]   # raster index 10 is the next row's start
    assert mask.sum() == 3


def test_mask_threshold_band_is_dropped_either_way():
    """Patches with |PC1| <= threshold are kept by neither branch."""
    t = np.zeros((16, 4), np.float32)
    t[:, 0] = np.linspace(-5, 5, 16)             # |PC1| never exceeds 10
    assert not dinov2_foreground_mask(t, (4, 4), MASKING).any()


def test_masking_config_validation():
    with pytest.raises(ValueError):
        MaskingConfig(threshold=10, kernel_size=2, border=0.2, center_keep_fraction=0.35, pca_solver="full", pca_random_state=None)
    with pytest.raises(ValueError):
        MaskingConfig(threshold=10, kernel_size=3, border=0.6, center_keep_fraction=0.35, pca_solver="full", pca_random_state=None)


def test_masking_pca_solver_switch():
    """AnomalyDINO's randomized solver (ADR-014 item 8) is available for the
    sanity check's controlled experiments; it needs a seed, and finds the same
    mask as the exact solver on a clear foreground."""
    import dataclasses

    fg = np.zeros((10, 10), bool)
    fg[2:8, 2:8] = True
    t = _tokens_with_foreground(10, 10, fg)
    rnd = dataclasses.replace(MASKING, pca_solver="randomized", pca_random_state=0)
    np.testing.assert_array_equal(dinov2_foreground_mask(t, (10, 10), rnd),
                                  dinov2_foreground_mask(t, (10, 10), MASKING))
    np.testing.assert_array_equal(dinov2_foreground_mask(t, (10, 10), rnd),
                                  dinov2_foreground_mask(t, (10, 10), rnd))      # seeded: repeatable
    for solver, state in (("randomized", None), ("full", 0), ("arpack", None), ("randomized", True)):
        with pytest.raises(ValueError):
            dataclasses.replace(MASKING, pca_solver=solver, pca_random_state=state)
    base = {"threshold": 10, "kernel_size": 3, "border": 0.2, "center_keep_fraction": 0.35}
    with pytest.raises(KeyError):
        MaskingConfig.from_mapping(base)                                         # no hidden default


def test_switches_change_the_cache_fingerprint():
    import dataclasses

    ext = TinyExtractor(supports_masking=True)
    fp = cache_fingerprint(ext, PRE, MASKING, dtype="float16")[0]
    assert fp != cache_fingerprint(ext, dataclasses.replace(PRE, decoder="opencv"), MASKING, dtype="float16")[0]
    rnd = dataclasses.replace(MASKING, pca_solver="randomized", pca_random_state=0)
    assert fp != cache_fingerprint(ext, PRE, rnd, dtype="float16")[0]


# --------------------------------------------------------------- cache

class TinyExtractor(FeatureExtractor):
    """Deterministic stand-in: average-pools 4x4 cells into 3 channels + their square."""

    def __init__(self, supports_masking: bool) -> None:
        super().__init__()
        self.name = "tiny"
        self.patch_multiple = 4
        self.feature_dim = 6
        self.supports_masking = supports_masking
        self.weights_sha256 = None
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        p = torch.nn.functional.avg_pool2d(x, 4)                  # (B, 3, h, w)
        return torch.cat([p, p * p], dim=1).permute(0, 2, 3, 1).float() * 30


PRE = PreprocessConfig(resize_mode="smaller_edge", size=16, patch_multiple=4,
                       interpolation="bilinear", mean=IMAGENET_MEAN, std=IMAGENET_STD, decoder="pil")


def _samples(fake_mvtec):
    r = MVTecAD(fake_mvtec.root)
    return r.train_good("bottle") + r.samples("bottle", "test")


def test_cache_builds_once_and_reloads(fake_mvtec, tmp_path):
    samples = _samples(fake_mvtec)
    ext = TinyExtractor(supports_masking=True)
    c1, built1 = build_or_load(samples, ext, PRE, cache_root=tmp_path, dataset="mvtec_ad",
                               category="bottle", dtype="float16", masking_cfg=MASKING, provenance=CLEAN)
    calls = ext.calls
    c2, built2 = build_or_load(samples, ext, PRE, cache_root=tmp_path, dataset="mvtec_ad",
                               category="bottle", dtype="float16", masking_cfg=MASKING, provenance=CLEAN)
    assert built1 and not built2 and ext.calls == calls == len(samples)
    assert c1.directory == c2.directory
    assert np.load(c1.directory / "features.npy").dtype == np.float16

    meta = c2.metadata
    assert meta["n_images"] == len(samples) and meta["dtype"] == "float16"
    assert meta["git_commit"] == "c" * 40 and meta["exploratory"] is False
    assert meta["fingerprint"] == cache_fingerprint(ext, PRE, MASKING, dtype="float16")[0]
    assert set(c2.relpaths) == {s.relpath for s in samples}

    f = c2.get(samples[0].relpath)
    assert f.grid == (4, 4) and f.features.shape == (16, 6) and f.features.dtype == torch.float32
    assert f.original_size == (32, 32) and f.resized_size == (16, 16)


def test_cached_features_and_masks_match_fresh_extraction(fake_mvtec, tmp_path):
    from fsad.data.preprocess import preprocess

    samples = _samples(fake_mvtec)
    ext = TinyExtractor(supports_masking=True)
    cache, _ = build_or_load(samples, ext, PRE, cache_root=tmp_path, dataset="mvtec_ad",
                             category="bottle", dtype="float16", masking_cfg=MASKING, provenance=CLEAN)
    for s in samples[:3]:
        fresh = ext(torch.from_numpy(preprocess(s.image_path, PRE).array)[None])[0].reshape(-1, 6)
        got = cache.get(s.relpath)
        np.testing.assert_array_equal(got.features.numpy(), fresh.numpy().astype(np.float16).astype(np.float32))
        # Masks come from the float32 features, before the float16 cast.
        np.testing.assert_array_equal(got.fg_mask, dinov2_foreground_mask(fresh.numpy(), got.grid, MASKING))


def test_changed_settings_select_a_different_cache(fake_mvtec, tmp_path):
    from dataclasses import replace

    samples = _samples(fake_mvtec)
    ext = TinyExtractor(supports_masking=False)
    a, _ = build_or_load(samples, ext, PRE, cache_root=tmp_path, dataset="mvtec_ad",
                         category="bottle", dtype="float16", masking_cfg=None, provenance=CLEAN)
    b, built = build_or_load(samples, ext, replace(PRE, interpolation="bicubic"), cache_root=tmp_path,
                             dataset="mvtec_ad", category="bottle", dtype="float16", masking_cfg=None, provenance=CLEAN)
    assert built and a.directory != b.directory


def test_changed_image_list_is_stale(fake_mvtec, tmp_path):
    samples = _samples(fake_mvtec)
    ext = TinyExtractor(supports_masking=False)
    build_or_load(samples, ext, PRE, cache_root=tmp_path, dataset="mvtec_ad", category="bottle",
                  dtype="float16", masking_cfg=None, provenance=CLEAN)
    with pytest.raises(StaleCacheError, match="different image list"):
        build_or_load(samples[1:], ext, PRE, cache_root=tmp_path, dataset="mvtec_ad",
                      category="bottle", dtype="float16", masking_cfg=None, provenance=CLEAN)


def test_exploratory_cache_refused_by_clean_run(fake_mvtec, tmp_path):
    samples = _samples(fake_mvtec)
    ext = TinyExtractor(supports_masking=False)
    kw = dict(cache_root=tmp_path, dataset="mvtec_ad", category="bottle", dtype="float16", masking_cfg=None)
    build_or_load(samples, ext, PRE, provenance=EXPLORATORY, **kw)
    with pytest.raises(CacheProvenanceError):
        build_or_load(samples, ext, PRE, provenance=CLEAN, **kw)
    _, built = build_or_load(samples, ext, PRE, provenance=EXPLORATORY, **kw)
    assert not built


def test_cache_argument_checks(fake_mvtec, tmp_path):
    samples = _samples(fake_mvtec)
    kw = dict(cache_root=tmp_path, dataset="mvtec_ad", category="bottle", provenance=CLEAN)
    with pytest.raises(ValueError, match="masking_cfg is required"):
        build_or_load(samples, TinyExtractor(True), PRE, dtype="float16", masking_cfg=None, **kw)
    with pytest.raises(ValueError, match="does not support masking"):
        build_or_load(samples, TinyExtractor(False), PRE, dtype="float16", masking_cfg=MASKING, **kw)
    with pytest.raises(ValueError, match="duplicate"):
        build_or_load(samples + samples[:1], TinyExtractor(False), PRE, dtype="float16", masking_cfg=None, **kw)


def test_float32_cache_stores_features_exactly(fake_mvtec, tmp_path):
    """The float32 cache (ADR-014 precision check) holds the extraction unrounded."""
    from fsad.data.preprocess import preprocess

    samples = _samples(fake_mvtec)
    ext = TinyExtractor(supports_masking=False)
    kw = dict(cache_root=tmp_path, dataset="mvtec_ad", category="bottle", masking_cfg=None, provenance=CLEAN)
    half, _ = build_or_load(samples, ext, PRE, dtype="float16", **kw)
    full, built = build_or_load(samples, ext, PRE, dtype="float32", **kw)
    assert built and half.directory != full.directory
    assert full.metadata["dtype"] == "float32" and np.load(full.directory / "features.npy").dtype == np.float32
    s = samples[0]
    fresh = ext(torch.from_numpy(preprocess(s.image_path, PRE).array)[None])[0].reshape(-1, 6)
    np.testing.assert_array_equal(full.get(s.relpath).features.numpy(), fresh.numpy())
    with pytest.raises(ValueError, match="cache dtype"):
        build_or_load(samples, ext, PRE, dtype="bfloat16", **kw)


# ------------------------------------------------------- rotated support views

from fsad.features.augment import ANOMALYDINO_ANGLES  # noqa: E402
from fsad.features.cache import build_or_load_support_views  # noqa: E402


def _support(fake_mvtec, n=2):
    return MVTecAD(fake_mvtec.root).train_good("bottle")[:n]


def test_support_views_build_once_then_reload(fake_mvtec, tmp_path):
    support = _support(fake_mvtec)
    ext = TinyExtractor(supports_masking=True)
    kw = dict(angles=ANOMALYDINO_ANGLES, cache_root=tmp_path, dataset="mvtec_ad", category="bottle",
              dtype="float16")
    a = build_or_load_support_views(support, ext, PRE, provenance=CLEAN, **kw)
    calls = ext.calls
    b = build_or_load_support_views(support, ext, PRE, provenance=CLEAN, **kw)
    assert (a.images_built, b.images_built) == (2, 0) and calls == ext.calls == 16
    assert len(b.views) == 16 and b.n_views_per_image == 8 and a.directory == b.directory
    assert all(v.fg_mask is None for v in b.views)                 # support views are never masked
    assert b.entry_commits == ("c" * 40, "c" * 40)
    for va, vb in zip(a.views, b.views):
        assert torch.equal(va.features, vb.features)

    # Lazily filled: a third image adds one entry and reuses the two cached ones.
    c = build_or_load_support_views(_support(fake_mvtec, 3), ext, PRE, provenance=CLEAN, **kw)
    assert c.images_built == 1 and len(c.views) == 24


def test_unrotated_view_equals_the_plain_cache(fake_mvtec, tmp_path):
    """Angle 0 goes through warpAffine too, and it is exact: the view equals the plain feature."""
    support = _support(fake_mvtec)
    ext = TinyExtractor(supports_masking=False)
    plain, _ = build_or_load(support, ext, PRE, cache_root=tmp_path, dataset="mvtec_ad", category="bottle",
                             dtype="float16", masking_cfg=None, provenance=CLEAN)
    sv = build_or_load_support_views(support, ext, PRE, angles=ANOMALYDINO_ANGLES, cache_root=tmp_path,
                                     dataset="mvtec_ad", category="bottle", dtype="float16", provenance=CLEAN)
    for i, s in enumerate(support):
        assert torch.equal(sv.views[8 * i].features, plain.get(s.relpath).features)
        assert not torch.equal(sv.views[8 * i + 2].features, plain.get(s.relpath).features)


def test_support_views_refuse_anything_but_train_good(fake_mvtec, tmp_path):
    r = MVTecAD(fake_mvtec.root)
    kw = dict(angles=ANOMALYDINO_ANGLES, cache_root=tmp_path, dataset="mvtec_ad", category="bottle",
              dtype="float16", provenance=CLEAN)
    for bad in (r.samples("bottle", "test")[0], [s for s in r.samples("bottle", "test") if s.label][0]):
        with pytest.raises(ValueError, match="train/good only"):
            build_or_load_support_views([bad], TinyExtractor(False), PRE, **kw)
    assert not (tmp_path / "mvtec_ad").exists()


def test_support_views_provenance_and_settings(fake_mvtec, tmp_path):
    support = _support(fake_mvtec, 1)
    ext = TinyExtractor(False)
    kw = dict(cache_root=tmp_path, dataset="mvtec_ad", category="bottle", dtype="float16")
    build_or_load_support_views(support, ext, PRE, angles=ANOMALYDINO_ANGLES, provenance=EXPLORATORY, **kw)
    with pytest.raises(CacheProvenanceError):
        build_or_load_support_views(support, ext, PRE, angles=ANOMALYDINO_ANGLES, provenance=CLEAN, **kw)
    other = build_or_load_support_views(support, ext, PRE, angles=(0, 180), provenance=CLEAN, **kw)
    assert other.images_built == 1 and len(other.views) == 2
    with pytest.raises(ValueError, match="distinct"):
        build_or_load_support_views(support, ext, PRE, angles=(0, 0), provenance=CLEAN, **kw)
