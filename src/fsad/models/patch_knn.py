"""Patch-kNN anomaly detector in the style of AnomalyDINO.

Conventions, from dammsi/AnomalyDINO at commit
``dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0`` unless stated (file:line at that
commit). Each is a config field (``configs/*.yaml``), so a run records which it
used.

Memory bank
    All patch features of all support images, unmasked. AnomalyDINO masks
    reference images only under ``--mask_ref_images``, off by default
    (``run_anomalydino.py:41``, ``src/detection.py:102-103``).

Distance (``metric``)
    AnomalyDINO default ``knn_metric="L2_normalized"`` (``run_anomalydino.py:31``):
    features L2-normalised, faiss squared L2, halved (``detection.py:120-121,
    172-177``), i.e. ``1 - cosine similarity`` = our ``"cosine"``. PatchCore uses
    faiss ``IndexFlatL2`` (squared L2, no square root; ``patchcore/common.py:48,
    80``) = our ``"sqeuclidean"``.

Neighbours (``k_neighbors``)
    Both default to 1 (``run_anomalydino.py:33``; PatchCore
    ``sample_training.sh:10`` ``--anomaly_scorer_num_nn 1``). For k > 1 both
    average the k distances (``detection.py:168-169,175-176``;
    ``patchcore/common.py:349``). AnomalyDINO takes the square root *after*
    averaging squared distances under plain L2 (``detection.py:170``). Ours
    averages distances in the configured metric, which matches AnomalyDINO for
    ``"cosine"`` and PatchCore for ``"sqeuclidean"``.

Masked patches
    With masking on, background test patches get distance 0
    (``detection.py:179-180``) and still count in the image score.

Image score (``image_score``)
    ``"mean_top1p"``: mean of the top ``int(0.01 * N)`` patch distances, or the
    maximum if that is 0 (``src/post_eval.py:306-310``). It is computed on the
    raw patch grid, not the smoothed map: ``detection.py:187`` and
    ``eval_classification``, ``post_eval.py:385,415-416``, the evaluation default.
    ``"max"``: PatchCore's maximum patch score (``patchcore/patchcore.py:213-218,
    313-320``).

Anomaly map (``smoothing_sigma``)
    The patch grid is bilinearly upsampled to the image's **native** size, then
    Gaussian-smoothed with sigma 4 (``src/utils.py:53-58``: ``cv2.resize`` with
    ``INTER_LINEAR``, then ``scipy.ndimage.gaussian_filter(sigma=4)``, both at
    native resolution). This is the ADR-010 primary setting. Upsampling here uses
    ``torch`` bilinear with ``align_corners=False``, which tests show agrees with
    ``cv2.INTER_LINEAR`` on float maps (``tests/test_detector.py``).

Scoring conventions (``detector.convention``, ADR-014)
    A config names the convention it follows, and the fields must match it
    (:data:`CONVENTIONS`), so a run cannot be labelled with one convention while
    using another.

    - ``"anomalydino"``: cosine, k = 1, mean of the top 1%, sigma 4, as above.
      Used by every backbone in the backbone comparison (RQ1c), so only the
      features change between DINOv2 and WideResNet-50.
    - ``"patchcore"``: squared L2, k = 1, maximum, sigma 4. The
      PatchCore-faithful WideResNet-50 baseline, labelled as a baseline. PatchCore
      neither masks nor rotates, so this convention requires both off.
    - ``"custom"``: unchecked, for ablations. The results file records it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch

from fsad.models.knn import METRICS, knn_search

__all__ = ["CONVENTIONS", "DetectorConfig", "PatchKNNDetector", "IMAGE_SCORES", "check_convention",
           "mean_top1p"]

IMAGE_SCORES: tuple[str, ...] = ("mean_top1p", "max")

#: Field values each named scoring convention fixes. Sources: module docstring.
CONVENTIONS: dict[str, dict[str, Any] | None] = {
    "anomalydino": {"metric": "cosine", "k_neighbors": 1, "image_score": "mean_top1p",
                    "smoothing_sigma": 4.0},
    "patchcore": {"metric": "sqeuclidean", "k_neighbors": 1, "image_score": "max",
                  "smoothing_sigma": 4.0, "masking": False, "rotation": False},
    "custom": None,
}


def check_convention(convention: str, cfg: "DetectorConfig", *, rotation: bool) -> None:
    """Refuse a config whose fields contradict the convention it names.

    ``rotation`` is whether support rotation is applied in this run.
    """
    if convention not in CONVENTIONS:
        raise ValueError(f"detector.convention must be one of {sorted(CONVENTIONS)}, got {convention!r}")
    fixed = CONVENTIONS[convention]
    if fixed is None:
        return
    actual = {"metric": cfg.metric, "k_neighbors": cfg.k_neighbors, "image_score": cfg.image_score,
              "smoothing_sigma": cfg.smoothing_sigma, "masking": cfg.masking, "rotation": rotation}
    wrong = {k: (actual[k], v) for k, v in fixed.items() if actual[k] != v}
    if wrong:
        detail = ", ".join(f"{k}={a!r} (convention: {v!r})" for k, (a, v) in wrong.items())
        raise ValueError(f"detector.convention {convention!r} contradicts the config: {detail}")
_DTYPES = {"float32": torch.float32, "float64": torch.float64}


@dataclass(frozen=True)
class DetectorConfig:
    metric: Literal["euclidean", "sqeuclidean", "cosine"]
    k_neighbors: int
    image_score: Literal["mean_top1p", "max"]
    smoothing_sigma: float
    """Gaussian sigma in native-resolution pixels; 0 disables smoothing."""
    masking: bool
    """Zero the distances of background test patches (DINOv2 only). The config
    holds a *policy* (``fsad.features.policy``); this is its resolution for the
    run's category."""
    query_chunk: int
    bank_chunk: int
    compute_dtype: Literal["float32", "float64"]
    refine: int

    def __post_init__(self) -> None:
        if self.metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}")
        if self.image_score not in IMAGE_SCORES:
            raise ValueError(f"image_score must be one of {IMAGE_SCORES}")
        if self.k_neighbors < 1:
            raise ValueError("k_neighbors must be >= 1")
        if self.smoothing_sigma < 0:
            raise ValueError("smoothing_sigma must be >= 0")
        if self.compute_dtype not in _DTYPES:
            raise ValueError(f"compute_dtype must be one of {sorted(_DTYPES)}")

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any], *, masking: bool) -> "DetectorConfig":
        """``masking`` is the resolved policy (``fsad.features.policy.resolve_masking``)."""
        knn = cfg["knn"]
        return cls(
            metric=cfg["metric"], k_neighbors=int(cfg["k_neighbors"]),
            image_score=cfg["image_score"], smoothing_sigma=float(cfg["smoothing_sigma"]),
            masking=bool(masking), query_chunk=int(knn["query_chunk"]),
            bank_chunk=int(knn["bank_chunk"]), compute_dtype=knn["compute_dtype"],
            refine=int(knn["refine"]),
        )


def mean_top1p(distances: np.ndarray) -> float:
    """AnomalyDINO's image score (``src/post_eval.py:306-310``)."""
    d = np.asarray(distances, dtype=np.float64).reshape(-1)
    n = int(len(d) * 0.01)
    if n == 0:
        return float(np.max(d))
    return float(np.mean(np.sort(d)[::-1][:n]))


class PatchKNNDetector:
    def __init__(self, cfg: DetectorConfig, device: torch.device | str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.bank: torch.Tensor | None = None

    def fit(self, support: Sequence[torch.Tensor]) -> "PatchKNNDetector":
        """Memory bank from the support images' ``(n_i, D)`` patch features."""
        if not support:
            raise ValueError("need at least one support image")
        dims = {f.shape[1] for f in support}
        if len(dims) != 1:
            raise ValueError(f"support features disagree in dimension: {sorted(dims)}")
        self.bank = torch.cat([f.float() for f in support], dim=0).to(self.device)
        if self.cfg.k_neighbors > self.bank.shape[0]:
            raise ValueError("k_neighbors exceeds the memory bank size")
        return self

    def patch_distances(self, features: torch.Tensor, fg_mask: np.ndarray | None) -> np.ndarray:
        """Per-patch distance to the memory bank, float64, raster order."""
        if self.bank is None:
            raise RuntimeError("fit() first")
        n = features.shape[0]
        keep = np.ones(n, dtype=bool)
        if self.cfg.masking:
            if fg_mask is None:
                raise ValueError("masking is on but no foreground mask was provided")
            keep = np.asarray(fg_mask, dtype=bool)
            if keep.shape != (n,):
                raise ValueError(f"mask shape {keep.shape} does not match {n} patches")
        out = np.zeros(n, dtype=np.float64)                 # masked-out patches: 0
        if keep.any():
            d, _ = knn_search(
                features[torch.from_numpy(keep)].to(self.device), self.bank, self.cfg.k_neighbors,
                metric=self.cfg.metric, query_chunk=self.cfg.query_chunk,
                bank_chunk=self.cfg.bank_chunk, compute_dtype=_DTYPES[self.cfg.compute_dtype],
                refine=self.cfg.refine,
            )
            out[keep] = d.mean(dim=1).cpu().numpy()
        return out

    def image_score(self, patch_distances: np.ndarray) -> float:
        if self.cfg.image_score == "mean_top1p":
            return mean_top1p(patch_distances)
        return float(np.max(patch_distances))

    def anomaly_map(self, patch_grid: np.ndarray, native_size: tuple[int, int]) -> np.ndarray:
        """Upsample to native ``(H, W)`` and smooth (ADR-010)."""
        from scipy.ndimage import gaussian_filter

        from fsad.eval.resolution import resize_anomaly_map

        amap = resize_anomaly_map(np.asarray(patch_grid, dtype=np.float32), tuple(native_size))
        if self.cfg.smoothing_sigma > 0:
            amap = gaussian_filter(amap, sigma=self.cfg.smoothing_sigma)
        return amap

    def score(
        self, features: torch.Tensor, grid: tuple[int, int], fg_mask: np.ndarray | None,
        native_size: tuple[int, int],
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """``(image_score, patch_grid (h, w), anomaly_map (H, W))`` for one image."""
        dist = self.patch_distances(features, fg_mask)
        grid_map = dist.reshape(grid)
        return self.image_score(dist), grid_map, self.anomaly_map(grid_map, native_size)
