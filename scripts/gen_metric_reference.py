#!/usr/bin/env python3
"""Regenerate the AUPRO/AUROC reference fixtures from MVTec's official code.

The official MVTec AD evaluation code is **not** vendored in this repository.
This script downloads nothing: point it at an already-extracted copy, run it, and
it writes the inputs and the expected numbers into ``tests/fixtures/``.

    python scripts/gen_metric_reference.py \\
        --official-dir /path/to/mvtec_ad_evaluation \\
        --tarball /path/to/mvtec_ad_evaluation.tar.xz

Get the official code from
https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_ad_evaluation.tar.xz
(linked from https://www.mvtec.com/company/research/datasets/mvtec-ad).

Licence. That code is BSD-3-Clause, "Copyright 2022 MVTec Software GmbH" --
permissive, and distinct from the CC BY-NC-SA 4.0 that covers the *data*.
BSD-3-Clause would in fact permit vendoring it here, provided the copyright
notice and disclaimer were retained. It is deliberately not vendored anyway:
only the generated numbers are committed, which keeps a 2019-era code path and
its ``tifffile``/``scipy.ndimage.measurements`` dependencies out of the test
suite, and leaves nothing to keep in sync. The licence is recorded in the output
so the provenance survives without the code.

Determinism. Every case is built from a fixed seed, so re-running this script at
the same commit reproduces the same fixtures. Per rule 1 of CLAUDE.md the output
records what produced it: source URL, the tarball's MD5, the licence, and the
numpy/scipy versions in use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
import warnings
from datetime import date
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "tests" / "fixtures"

SOURCE_URL = (
    "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/"
    "mvtec_ad_evaluation.tar.xz"
)
SOURCE_LICENSE = "BSD-3-Clause, Copyright 2022 MVTec Software GmbH"

H, W = 24, 32
FPR_LIMITS = [0.3, 0.1, 1.0]


def _load_official(official_dir: Path):
    """Import the official helpers, stubbing what they import but never use."""
    if not (official_dir / "pro_curve_util.py").exists():
        raise SystemExit(
            f"{official_dir} does not look like mvtec_ad_evaluation "
            "(no pro_curve_util.py). Extract the tarball and point --official-dir "
            "at the directory it contains."
        )
    # generic_util imports tifffile at module scope purely for read_tiff, which
    # is never called here. Stubbing it avoids adding a dependency for a path we
    # do not exercise.
    sys.modules.setdefault("tifffile", types.ModuleType("tifffile"))
    sys.path.insert(0, str(official_dir))
    # The official code imports scipy.ndimage.measurements, deprecated since
    # scipy 1.10 and slated for removal in 2.0. It still resolves on the pinned
    # Kaggle scipy; silence the notice rather than patch their file.
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    from generic_util import trapezoid
    from pro_curve_util import compute_pro
    from roc_curve_util import compute_classification_roc

    return compute_pro, trapezoid, compute_classification_roc


def _blob(mask: np.ndarray, top: int, left: int, h: int, w: int) -> np.ndarray:
    mask[top : top + h, left : left + w] = 1
    return mask


def _pixel_cases() -> dict[str, tuple[list[np.ndarray], list[np.ndarray]]]:
    """Synthetic (masks, anomaly_maps) cases, each probing something specific."""
    cases: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    rng = np.random.default_rng(20261222)

    # Regions of several sizes, plus one anomaly-free image.
    gts, ams = [], []
    g = np.zeros((H, W), np.uint8)
    _blob(g, 2, 3, 5, 5)
    _blob(g, 15, 20, 2, 2)
    gts.append(g)
    ams.append(rng.random((H, W), dtype=np.float32))
    g = np.zeros((H, W), np.uint8)
    _blob(g, 10, 10, 1, 1)  # single-pixel region
    gts.append(g)
    ams.append(rng.random((H, W), dtype=np.float32))
    gts.append(np.zeros((H, W), np.uint8))  # anomaly-free
    ams.append(rng.random((H, W), dtype=np.float32))
    g = np.zeros((H, W), np.uint8)
    _blob(g, 0, 0, 8, 8)  # region touching the image border
    gts.append(g)
    ams.append(rng.random((H, W), dtype=np.float32))
    cases["random_mixed_regions"] = (gts, ams)

    cases["perfect"] = (
        [g.copy() for g in gts],
        [g.astype(np.float32) for g in gts],
    )
    cases["inverted"] = (
        [g.copy() for g in gts],
        [1.0 - g.astype(np.float32) for g in gts],
    )

    # Heavy ties: only four distinct scores, exercising the dedupe path.
    cases["tied_scores"] = (
        [g.copy() for g in gts],
        [np.floor(rng.random((H, W)) * 4).astype(np.float32) for _ in gts],
    )

    # A 100-pixel region scored high and a 4-pixel region scored low, so PRO
    # saturates at 0.5 despite 96% of anomalous pixels being found. This is the
    # case worked out by hand in tests/test_metrics.py.
    g = np.zeros((H, W), np.uint8)
    _blob(g, 1, 1, 10, 10)
    _blob(g, 20, 25, 2, 2)
    am = np.full((H, W), 0.1, np.float32)
    am[1:11, 1:11] = 0.9
    cases["size_asymmetry"] = ([g], [am])

    # A diagonal chain: one region under 8-connectivity, six under 4. This is
    # what pins the connectivity choice.
    g = np.zeros((H, W), np.uint8)
    for i in range(6):
        g[5 + i, 5 + i] = 1
    cases["diagonal_connectivity"] = (
        [g, np.zeros((H, W), np.uint8)],
        [rng.random((H, W), dtype=np.float32) for _ in range(2)],
    )
    return cases


def _image_cases() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(7)
    labels = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1])
    return {
        "image_random": (labels, rng.random(10)),
        "image_perfect": (labels, labels.astype(np.float64)),
        "image_inverted": (labels, 1.0 - labels.astype(np.float64)),
        "image_ties": (labels, np.array([0.5] * 5 + [0.9] * 5)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--official-dir", type=Path, required=True)
    ap.add_argument("--tarball", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    compute_pro, trapezoid, compute_roc = _load_official(args.official_dir)
    from scipy.ndimage import label

    arrays: dict[str, np.ndarray] = {}
    expected: dict[str, dict[str, float | int]] = {}

    for name, (gts, ams) in _pixel_cases().items():
        gt_stack = np.stack(gts).astype(np.uint8)
        am_stack = np.stack(ams).astype(np.float32)
        arrays[f"{name}__masks"] = gt_stack
        arrays[f"{name}__maps"] = am_stack

        fprs, pros = compute_pro(
            anomaly_maps=list(am_stack), ground_truth_maps=list(gt_stack)
        )
        entry: dict[str, float | int] = {
            f"aupro@{lim}": float(trapezoid(fprs, pros, x_max=lim) / lim)
            for lim in FPR_LIMITS
        }
        binary = [int(np.any(x > 0)) for x in gt_stack]
        if 0 < sum(binary) < len(binary):
            f, t = compute_roc(list(am_stack), np.max, binary)
            entry["image_auroc_maxpool"] = float(trapezoid(f, t))
        entry["n_regions_8conn"] = int(
            sum(int(label(g != 0, np.ones((3, 3), dtype=int))[1]) for g in gt_stack)
        )
        expected[name] = entry
        print(f"  {name}: {entry}")

    for name, (labels, scores) in _image_cases().items():
        arrays[f"{name}__labels"] = labels.astype(np.int64)
        arrays[f"{name}__scores"] = scores.astype(np.float64)
        if 0 < int((labels != 0).sum()) < labels.size:
            # The official ROC takes anomaly maps, so wrap each score as a 1x1
            # map; max-pooling it returns the score unchanged.
            maps = [np.full((1, 1), s, np.float32) for s in scores]
            f, t = compute_roc(maps, np.max, list((labels != 0).astype(int)))
            expected[name] = {"image_auroc": float(trapezoid(f, t))}
            print(f"  {name}: {expected[name]}")

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "mvtec_reference.npz", **arrays)

    meta = {
        "_README": (
            "Reference values produced by MVTec's official MVTec AD evaluation "
            "code, run offline. That code is NOT vendored in this repository. "
            "Regenerate with scripts/gen_metric_reference.py."
        ),
        "source_url": SOURCE_URL,
        "source_md5": (
            hashlib.md5(args.tarball.read_bytes()).hexdigest()
            if args.tarball and args.tarball.exists()
            else None
        ),
        "source_license": SOURCE_LICENSE,
        "generated_utc": date.today().isoformat(),
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "fpr_limits": FPR_LIMITS,
        "expected": expected,
    }
    (args.out / "mvtec_reference.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n"
    )
    print(f"\nwrote {args.out / 'mvtec_reference.npz'} and mvtec_reference.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
