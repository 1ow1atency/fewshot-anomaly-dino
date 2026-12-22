"""Per-category masking and rotation settings, ported from AnomalyDINO.

AnomalyDINO (dammsi/AnomalyDINO, commit
``dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0``; file:line at that commit) decides,
per dataset and category, whether test images are masked and whether support
images are augmented by rotation. Both come from one ``--preprocess`` option,
default ``"agnostic"`` (``run_anomalydino.py:23``), resolved in
``get_dataset_info`` (``src/utils.py:100-236``).

Here the two decisions are separate config keys, so each can be a factor of its
own (ADR-014):

- ``detector.masking``: ``"none"`` | ``"all"`` | ``"anomalydino_table"``
- ``augmentation.rotation``: ``"none"`` | ``"agnostic"`` | ``"informed"``

Every AnomalyDINO preprocess option corresponds to exactly one pair:

=============================  =====================  ==============
AnomalyDINO ``--preprocess``   ``detector.masking``   ``rotation``
=============================  =====================  ==============
``agnostic`` (their default)   ``anomalydino_table``  ``agnostic``
``informed``                   ``anomalydino_table``  ``informed``
``masking_only``               ``anomalydino_table``  ``none``
``agnostic_no_mask``           ``none``               ``agnostic``
``informed_no_mask``           ``none``               ``informed``
``force_no_mask_no_rotation``  ``none``               ``none``
``force_mask_no_rotation``     ``all``                ``none``
``force_no_mask_rotation``     ``none``               ``agnostic``
``force_mask_rotation``        ``all``                ``agnostic``
=============================  =====================  ==============

``"agnostic"`` rotation means every category, on every dataset
(``src/utils.py:164-165, 193-194, 213, 229-234``).

**Datasets other than MVTec AD and VisA.** AnomalyDINO falls back to no masking
plus rotation for an unknown dataset (``src/utils.py:197-213``), whatever the
preprocess option. That fallback is a default, not a measured table. Here the
table-based policies (``"anomalydino_table"``, ``"informed"``) therefore refuse a
dataset AnomalyDINO has no table for, so the choice is made explicitly in the
config. ``"none"``, ``"all"`` and ``"agnostic"`` apply to any dataset.

**Backbones.** AnomalyDINO masks with DINOv2 only and silently switches masking
off for other backbones (``run_anomalydino.py:78-80``). The pipeline refuses
instead: a masking policy other than ``"none"`` with a non-DINOv2 backbone is a
config error.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "MASKING_POLICIES",
    "MVTEC_INFORMED_ROTATION",
    "MVTEC_MASKING",
    "ROTATION_POLICIES",
    "VISA_CATEGORIES",
    "Resolved",
    "resolve_masking",
    "resolve_rotation",
]

MASKING_POLICIES: tuple[str, ...] = ("none", "all", "anomalydino_table")
ROTATION_POLICIES: tuple[str, ...] = ("none", "agnostic", "informed")

_SRC = "AnomalyDINO dd35b0f"

#: MVTec AD masking table for ``agnostic`` / ``informed`` / ``masking_only``
#: (``src/utils.py:129-144``). AnomalyDINO's comment says it was set with the
#: "Masking Test" of its paper (``src/utils.py:126``).
MVTEC_MASKING: dict[str, bool] = {
    "bottle": False, "cable": False, "capsule": True, "carpet": False,
    "grid": False, "hazelnut": True, "leather": False, "metal_nut": False,
    "pill": True, "screw": True, "tile": False, "toothbrush": True,
    "transistor": False, "wood": False, "zipper": False,
}

#: MVTec AD rotation table for ``informed`` (``src/utils.py:147-162``): only
#: hazelnut and screw, whose training images vary in orientation.
MVTEC_INFORMED_ROTATION: dict[str, bool] = {
    c: c in ("hazelnut", "screw") for c in MVTEC_MASKING
}

#: VisA categories (``src/utils.py:173``). Masking is on for all of them
#: (``src/utils.py:190-191``); ``informed`` rotates none of them
#: (``src/utils.py:195-196``).
VISA_CATEGORIES: tuple[str, ...] = (
    "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
    "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
)

# Reader names (fsad.data.mvtec.MVTecAD.name, fsad.data.visa.VisA.name).
_MVTEC, _VISA = "mvtec_ad", "visa"


@dataclass(frozen=True)
class Resolved:
    """A policy resolved for one category: the decision and where it came from."""

    policy: str
    applied: bool
    source: str

    def as_dict(self) -> dict[str, object]:
        return {"policy": self.policy, "applied": self.applied, "source": self.source}


def _check_table_category(dataset: str, category: str, policy: str) -> None:
    if dataset == _MVTEC:
        known = tuple(MVTEC_MASKING)
    elif dataset == _VISA:
        known = VISA_CATEGORIES
    else:
        raise ValueError(
            f"policy {policy!r} uses AnomalyDINO's per-category table, which covers "
            f"MVTec AD and VisA only, not {dataset!r}. AnomalyDINO's fallback for "
            "other datasets is a default, not a table (src/utils.py:197-213); "
            "choose an explicit policy in the config."
        )
    if category not in known:
        raise ValueError(f"AnomalyDINO's {dataset} table has no category {category!r}")


def resolve_masking(policy: str, dataset: str, category: str) -> Resolved:
    """Whether test images of ``category`` are masked under ``policy``."""
    if policy not in MASKING_POLICIES:
        raise ValueError(f"detector.masking must be one of {MASKING_POLICIES}, got {policy!r}")
    if policy == "none":
        return Resolved(policy, False, "policy none")
    if policy == "all":
        return Resolved(policy, True, f"policy all ({_SRC} force_mask_*, src/utils.py:226-234)")
    _check_table_category(dataset, category, policy)
    if dataset == _MVTEC:
        return Resolved(policy, MVTEC_MASKING[category], f"{_SRC} src/utils.py:129-144")
    return Resolved(policy, True, f"{_SRC} src/utils.py:190-191")


def resolve_rotation(policy: str, dataset: str, category: str) -> Resolved:
    """Whether support images of ``category`` are rotation-augmented under ``policy``."""
    if policy not in ROTATION_POLICIES:
        raise ValueError(f"augmentation.rotation must be one of {ROTATION_POLICIES}, got {policy!r}")
    if policy == "none":
        return Resolved(policy, False, "policy none")
    if policy == "agnostic":
        return Resolved(policy, True, f"{_SRC} agnostic, src/utils.py:164-165,193-194")
    _check_table_category(dataset, category, policy)
    if dataset == _MVTEC:
        return Resolved(policy, MVTEC_INFORMED_ROTATION[category], f"{_SRC} src/utils.py:147-162")
    return Resolved(policy, False, f"{_SRC} src/utils.py:195-196")
