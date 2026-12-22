"""Zero-shot foreground masking for DINOv2 patch features, after AnomalyDINO.

Source: dammsi/AnomalyDINO at commit
``dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0`` (Apache-2.0),
``src/backbones.py:155-175`` (``DINOv2Wrapper.compute_background_mask``). File
and line numbers below refer to that commit.

The procedure, reproduced step by step with the same library calls:

1. Fit a one-component PCA on the image's own patch tokens (float32) and take
   each patch's projection. ``backbones.py:164-165``.
2. Keep patches whose projection exceeds ``threshold`` (10). ``backbones.py:166``.
3. **Adaptive flip.** If at most 35% of the central crop (``border`` = 0.2 off
   each side) is kept, the sign is taken to be wrong and ``-projection >
   threshold`` is used instead. ``backbones.py:168-170``. Note this is not the
   complement of step 2: patches with ``|projection| <= threshold`` are dropped
   either way.
4. Dilate, then morphologically close, with a ``kernel_size`` x ``kernel_size``
   (3x3) kernel, via OpenCV. ``backbones.py:173-174``. **Quirk kept on purpose:**
   AnomalyDINO applies these to the flattened ``(N, 1)`` mask, not the 2-D
   grid, so they act only along the raster order (horizontally, wrapping across
   row ends). Its own comment at ``backbones.py:172`` says it is "kept as in the
   paper for reproducibility". This implementation does the same.

Where AnomalyDINO calls it (``src/detection.py``): on **test** images when
masking is on (``:155-158``), and on reference images only if
``--mask_ref_images`` is set, which defaults to off (``run_anomalydino.py:41``,
``detection.py:102``). Masked-out test patches get distance 0
(``detection.py:179-180``). The threshold is calibrated on last-block features
(``backbones.py:160``), which is what :mod:`fsad.features.backbones` extracts.

One deliberate deviation: the PCA uses ``svd_solver="full"`` (exact and
deterministic) where AnomalyDINO uses ``"randomized"`` with no ``random_state``
(``backbones.py:164``), which draws from NumPy's global RNG. Both report the
same leading component up to the randomized solver's approximation error, and
both apply scikit-learn's ``svd_flip(u_based_decision=False)`` sign convention
(scikit-learn 1.6.1, ``PCA._fit_full`` and ``PCA._fit_truncated``). AnomalyDINO
does not pin scikit-learn, and the sign convention matters here because of the
threshold in step 2.

The solver is a config field so the deviation can be switched off for the
sanity check's controlled experiments (ADR-014 item 8, docs/sanity_check.md):
``pca_solver: randomized`` runs AnomalyDINO's solver, with ``pca_random_state``
as its seed. AnomalyDINO passes no seed; a fixed one keeps a re-run identical
(CLAUDE.md §3), and is one draw of the same algorithm. ``pca_solver: full``
requires ``pca_random_state: null``. Every config uses ``full``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

__all__ = ["PCA_SOLVERS", "MaskingConfig", "dinov2_foreground_mask"]

#: PCA solvers the masking step offers.
PCA_SOLVERS: tuple[str, ...] = ("full", "randomized")


@dataclass(frozen=True)
class MaskingConfig:
    """AnomalyDINO's masking constants. No defaults in code: ``configs/`` holds
    them, and the cache fingerprint includes them."""

    threshold: float            # backbones.py:155 (default 10, passed as 10 at detection.py:102,156)
    kernel_size: int            # backbones.py:155 (default 3)
    border: float               # backbones.py:155 (default 0.2)
    center_keep_fraction: float  # backbones.py:169 (literal 0.35)
    pca_solver: str             # "full" (ours) or "randomized" (backbones.py:164)
    pca_random_state: int | None  # required with "randomized", null with "full"

    def __post_init__(self) -> None:
        if self.pca_solver not in PCA_SOLVERS:
            raise ValueError(f"pca_solver must be one of {PCA_SOLVERS}, got {self.pca_solver!r}")
        if self.pca_solver == "randomized" and (
                isinstance(self.pca_random_state, bool) or not isinstance(self.pca_random_state, int)):
            raise ValueError("pca_solver randomized needs an integer pca_random_state")
        if self.pca_solver == "full" and self.pca_random_state is not None:
            raise ValueError("pca_solver full takes pca_random_state: null")
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd int, got {self.kernel_size}")
        if not 0.0 <= self.border < 0.5:
            raise ValueError(f"border must be in [0, 0.5), got {self.border}")
        if not 0.0 <= self.center_keep_fraction <= 1.0:
            raise ValueError("center_keep_fraction must be in [0, 1]")

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> "MaskingConfig":
        return cls(
            threshold=float(cfg["threshold"]),
            kernel_size=int(cfg["kernel_size"]),
            border=float(cfg["border"]),
            center_keep_fraction=float(cfg["center_keep_fraction"]),
            pca_solver=cfg["pca_solver"],
            pca_random_state=cfg["pca_random_state"],
        )


def dinov2_foreground_mask(
    tokens: np.ndarray, grid: tuple[int, int], cfg: MaskingConfig
) -> np.ndarray:
    """Boolean foreground mask over the ``N = h * w`` patches, raster order.

    Args:
        tokens: ``(N, D)`` last-block DINOv2 patch tokens of one image, float32.
        grid: ``(h, w)``.
    """
    import cv2
    from sklearn.decomposition import PCA

    tokens = np.asarray(tokens)
    h, w = grid
    if tokens.ndim != 2 or tokens.shape[0] != h * w:
        raise ValueError(f"tokens {tokens.shape} do not match grid {grid}")
    if tokens.shape[0] < 2:
        raise ValueError("masking needs at least two patches")

    first_pc = PCA(n_components=1, svd_solver=cfg.pca_solver,
                   random_state=cfg.pca_random_state).fit_transform(tokens.astype(np.float32))
    mask = first_pc > cfg.threshold                                         # (N, 1)
    centre = mask.reshape(grid)[
        int(h * cfg.border):int(h * (1 - cfg.border)),
        int(w * cfg.border):int(w * (1 - cfg.border)),
    ]
    if centre.sum() <= centre.size * cfg.center_keep_fraction:
        mask = -first_pc > cfg.threshold

    kernel = np.ones((cfg.kernel_size, cfg.kernel_size), np.uint8)
    mask = cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    return mask.reshape(-1)
