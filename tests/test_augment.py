"""AnomalyDINO's support rotation (fsad.features.augment).

The port was also checked once against AnomalyDINO's own ``augment_image``
(dammsi/AnomalyDINO @ dd35b0f, src/utils.py:35-50), extracted from their file:
bitwise identical on three image shapes. These tests pin the behaviour
independently of their code.
"""

from __future__ import annotations

import numpy as np
import pytest

from fsad.features.augment import ANOMALYDINO_ANGLES, rotate_image, rotated_views



def _img(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_anomalydino_angles():
    # augment_image's default (src/utils.py:35 at dd35b0f); 0 is one of the views.
    assert ANOMALYDINO_ANGLES == (0, 45, 90, 135, 180, 225, 270, 315)


def test_rotation_by_zero_is_the_identity():
    img = _img(37, 53)
    np.testing.assert_array_equal(rotate_image(img, 0), img)


def test_rotation_by_90_follows_the_documented_geometry():
    """Independent check of AnomalyDINO's rotate_image on a square image.

    Centre (w/2, h/2), counter-clockwise, same frame, reflect-101 border. For an
    n x n image the forward map is x' = y, y' = n - x, so dst[y', x'] =
    src[x', n - y']; column n falls outside and reflect-101 maps it to n - 2.
    The half-pixel offset of the centre is AnomalyDINO's, kept on purpose.
    """
    n = 8
    img = _img(n, n, seed=1)
    cols = n - np.arange(n)
    cols[cols == n] = n - 2
    expected = img[:, cols].transpose(1, 0, 2)
    np.testing.assert_array_equal(rotate_image(img, 90), expected)


def test_rotation_keeps_the_frame_and_makes_one_view_per_angle():
    img = _img(30, 44)
    views = rotated_views(img, ANOMALYDINO_ANGLES)
    assert len(views) == 8 and all(v.shape == img.shape and v.dtype == np.uint8 for v in views)
    with pytest.raises(ValueError):
        rotated_views(img, [])
