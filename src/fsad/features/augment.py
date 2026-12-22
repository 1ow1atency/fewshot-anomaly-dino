"""Support-image rotation augmentation, ported from AnomalyDINO.

From dammsi/AnomalyDINO at commit ``dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0``
(file:line at that commit):

- **Which images.** Reference (support) images only, never test images
  (``src/detection.py:91-95``; test images go straight to ``prepare_image``,
  ``:150-151``). Whether a category is augmented is decided per category by
  the preprocess setting: see :mod:`fsad.features.policy`.
- **Which rotations.** ``augment_image`` with its default angles
  ``(0, 45, 90, 135, 180, 225, 270, 315)`` degrees (``src/utils.py:35-43``).
  The call site passes no angles (``src/detection.py:93``), so these eight are
  what every run uses. The unrotated image is one of them (angle 0), so the
  memory bank holds 8 views per support image, not 9.
- **How.** ``rotate_image`` (``src/utils.py:46-50``):
  ``cv2.getRotationMatrix2D`` about ``(width / 2, height / 2)``, scale 1;
  ``cv2.warpAffine`` into the *same* size, ``INTER_LINEAR``,
  ``BORDER_DEFAULT`` (reflect-101). Corners rotated out of the frame are lost,
  and the uncovered area is filled by reflection. Ported unchanged below.
- **When.** On the decoded uint8 RGB image at native resolution, *before*
  resizing and normalisation (``src/detection.py:89-98``).
- **Masking.** The rotated views are not masked: reference masking is off by
  default (``run_anomalydino.py:41``, ``src/detection.py:102``).

Every view is a deterministic function of one training image. No randomness
is involved.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = ["ANOMALYDINO_ANGLES", "rotate_image", "rotated_views"]

#: ``augment_image``'s default angles (``src/utils.py:35``).
ANOMALYDINO_ANGLES: tuple[float, ...] = (0, 45, 90, 135, 180, 225, 270, 315)


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """AnomalyDINO's ``rotate_image`` (``src/utils.py:46-50``), unchanged.

    ``image`` is ``(height, width, channels)`` uint8. The output has the same
    shape.
    """
    import cv2

    image_center = tuple(np.array(image.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    return cv2.warpAffine(image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_DEFAULT)


def rotated_views(image: np.ndarray, angles: Sequence[float]) -> list[np.ndarray]:
    """``augment_image(img, "rotate", angles)`` (``src/utils.py:35-43``)."""
    if len(angles) == 0:
        raise ValueError("at least one rotation angle is required")
    return [rotate_image(image, a) for a in angles]
