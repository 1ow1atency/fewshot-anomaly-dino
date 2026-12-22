"""Image loading, grayscale conversion, resizing and the map back to native."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from PIL import Image

from fsad.data.preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PreprocessConfig,
    load_mask,
    load_rgb,
    preprocess,
    target_size,
    to_native,
)
from fsad.utils.provenance import repo_root
from tests.conftest import SIDE

CFG = PreprocessConfig(
    resize_mode="smaller_edge", size=448, patch_multiple=14,
    interpolation="bicubic", mean=IMAGENET_MEAN, std=IMAGENET_STD, decoder="pil",
)


def test_config_file_matches_documented_choices():
    cfg = PreprocessConfig.from_yaml(repo_root() / "configs" / "data.yaml")
    assert cfg == CFG


def test_grayscale_image_becomes_three_identical_channels(fake_mvtec):
    path = fake_mvtec.root / "grid" / "train" / "good" / "000.png"
    with Image.open(path) as img:
        assert img.mode == "L"
        original = np.asarray(img)
    rgb, was_gray = load_rgb(path, decoder="pil")
    assert was_gray
    assert rgb.shape == (SIDE, SIDE, 3) and rgb.dtype == np.uint8
    for c in range(3):
        np.testing.assert_array_equal(rgb[..., c], original)


def test_rgb_image_is_unchanged(fake_mvtec):
    path = fake_mvtec.root / "bottle" / "train" / "good" / "000.png"
    rgb, was_gray = load_rgb(path, decoder="pil")
    assert not was_gray
    with Image.open(path) as img:
        np.testing.assert_array_equal(rgb, np.asarray(img))


def test_preprocess_grayscale_output(fake_mvtec):
    out = preprocess(fake_mvtec.root / "grid" / "test" / "bent" / "000.png", CFG)
    assert out.array.shape == (3, 448, 448)
    assert out.array.dtype == np.float32
    assert out.info.original_size == (SIDE, SIDE)
    assert out.info.resized_size == (448, 448)
    assert out.info.was_grayscale


def test_normalisation_uses_configured_statistics(tmp_path):
    path = tmp_path / "flat.png"
    Image.fromarray(np.full((28, 42, 3), 128, np.uint8)).save(path)
    cfg = dataclasses.replace(CFG, size=28)
    out = preprocess(path, cfg)
    expected = (128 / 255 - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    for c in range(3):
        np.testing.assert_allclose(out.array[c], expected[c], atol=1e-5)


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ((1024, 1024), (448, 448)),
        ((700, 700), (448, 448)),
        # 448/700 * 1000 = 640 -> nearest multiple of 14 is 644.
        ((700, 1000), (448, 644)),
        ((1000, 700), (644, 448)),
    ],
)
def test_smaller_edge_target_size(original, expected):
    assert target_size(original, CFG) == expected


@pytest.mark.parametrize("h", [31, 300, 840, 900, 1000, 1024, 1562])
@pytest.mark.parametrize("w", [32, 500, 1024, 1500])
def test_target_size_is_always_on_the_patch_grid(h, w):
    th, tw = target_size((h, w), CFG)
    assert th % 14 == 0 and tw % 14 == 0
    assert min(th, tw) == 448


def test_square_mode():
    cfg = dataclasses.replace(CFG, resize_mode="square")
    assert target_size((700, 1000), cfg) == (448, 448)


@pytest.mark.parametrize(
    "change",
    [
        {"size": 450},  # not a multiple of 14
        {"resize_mode": "crop"},
        {"interpolation": "nearest"},
        {"patch_multiple": 0},
        {"std": (0.2, 0.0, 0.2)},
        {"mean": (0.5, 0.5)},
        {"decoder": "imageio"},
    ],
)
def test_invalid_config_rejected(change):
    with pytest.raises(ValueError):
        dataclasses.replace(CFG, **change)


def test_config_requires_every_key():
    mapping = {"resize_mode": "square", "size": 448, "patch_multiple": 14,
               "interpolation": "bicubic", "mean": IMAGENET_MEAN}  # no std
    with pytest.raises(KeyError):
        PreprocessConfig.from_mapping(mapping)


@pytest.mark.parametrize("rel", ["grid/train/good/000.png", "bottle/train/good/000.png",
                                 "bottle/test/broken_large/000.png"])
def test_opencv_decoding_equals_pil_on_png(fake_mvtec, rel):
    """AnomalyDINO decodes with OpenCV; for 8-bit PNGs (MVTec AD) it is the same
    array, so the decoder switch changes nothing there (ADR-014)."""
    path = fake_mvtec.root / rel
    pil, gray_pil = load_rgb(path, decoder="pil")
    cv, gray_cv = load_rgb(path, decoder="opencv")
    assert gray_pil == gray_cv and cv.dtype == np.uint8 and cv.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(cv, pil)


def test_decoder_is_required_and_checked(fake_mvtec, tmp_path):
    path = fake_mvtec.root / "bottle" / "train" / "good" / "000.png"
    with pytest.raises(TypeError):
        load_rgb(path)                                    # no default decoder
    with pytest.raises(ValueError, match="decoder"):
        load_rgb(path, decoder="imageio")
    broken = tmp_path / "x.png"
    broken.write_bytes(b"not an image")
    with pytest.raises(Exception):
        load_rgb(broken, decoder="opencv")


def test_load_mask_is_binary(fake_mvtec):
    mask = load_mask(fake_mvtec.root / "bottle" / "ground_truth" / "broken_large" / "000_mask.png")
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) == {0, 1}
    assert mask.sum() == 64


def test_to_native_restores_original_size(tmp_path):
    path = tmp_path / "wide.png"
    Image.fromarray(np.zeros((70, 100, 3), np.uint8)).save(path)
    info = preprocess(path, CFG).info
    assert info.resized_size == (448, 644)
    # A patch-grid map (32 x 46 for 14-pixel patches) goes straight to native.
    amap = np.random.default_rng(0).random((448 // 14, 644 // 14)).astype(np.float32)
    native = to_native(amap, info)
    assert native.shape == (70, 100)
