"""AnomalyDINO's per-category masking and rotation tables (fsad.features.policy).

Expected values are transcribed from dammsi/AnomalyDINO @ dd35b0f,
src/utils.py:100-236, independently of the module's own tables.
"""

from __future__ import annotations

import pytest

from fsad.features.policy import (
    MASKING_POLICIES,
    ROTATION_POLICIES,
    VISA_CATEGORIES,
    resolve_masking,
    resolve_rotation,
)

MVTEC = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill",
         "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
MVTEC_MASKED = {"capsule", "hazelnut", "pill", "screw", "toothbrush"}          # src/utils.py:129-144
MVTEC_INFORMED_ROTATED = {"hazelnut", "screw"}                                  # src/utils.py:147-162
VISA = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2",
        "pcb3", "pcb4", "pipe_fryum"]                                           # src/utils.py:173


def test_category_lists_match_anomalydino():
    assert list(VISA_CATEGORIES) == VISA


@pytest.mark.parametrize("category", MVTEC)
def test_mvtec_tables(category):
    m = resolve_masking("anomalydino_table", "mvtec_ad", category)
    assert m.applied is (category in MVTEC_MASKED) and "src/utils.py:129-144" in m.source
    r = resolve_rotation("informed", "mvtec_ad", category)
    assert r.applied is (category in MVTEC_INFORMED_ROTATED)
    assert resolve_rotation("agnostic", "mvtec_ad", category).applied is True


@pytest.mark.parametrize("category", VISA)
def test_visa_tables(category):
    assert resolve_masking("anomalydino_table", "visa", category).applied is True   # :190-191
    assert resolve_rotation("informed", "visa", category).applied is False         # :195-196
    assert resolve_rotation("agnostic", "visa", category).applied is True          # :193-194


def test_explicit_policies_apply_to_any_dataset():
    for ds, cat in (("mvtec_ad", "capsule"), ("visa", "pcb1"), ("mpdd", "bracket_black")):
        assert resolve_masking("none", ds, cat).applied is False
        assert resolve_masking("all", ds, cat).applied is True
        assert resolve_rotation("none", ds, cat).applied is False
        assert resolve_rotation("agnostic", ds, cat).applied is True


def test_table_policies_refuse_datasets_without_a_table():
    with pytest.raises(ValueError, match="MVTec AD and VisA only"):
        resolve_masking("anomalydino_table", "mpdd", "bracket_black")
    with pytest.raises(ValueError, match="MVTec AD and VisA only"):
        resolve_rotation("informed", "mpdd", "bracket_black")
    with pytest.raises(ValueError, match="no category"):
        resolve_masking("anomalydino_table", "mvtec_ad", "candle")


def test_unknown_policies_are_refused():
    assert MASKING_POLICIES == ("none", "all", "anomalydino_table")
    assert ROTATION_POLICIES == ("none", "agnostic", "informed")
    with pytest.raises(ValueError, match="detector.masking"):
        resolve_masking(True, "mvtec_ad", "bottle")                 # the old boolean form
    with pytest.raises(ValueError, match="augmentation.rotation"):
        resolve_rotation("all", "mvtec_ad", "bottle")


def test_resolution_is_recorded_with_its_source():
    d = resolve_masking("anomalydino_table", "mvtec_ad", "screw").as_dict()
    assert d == {"policy": "anomalydino_table", "applied": True,
                 "source": "AnomalyDINO dd35b0f src/utils.py:129-144"}
