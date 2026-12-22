"""Reporting refuses dirty-tree and exploratory inputs by default (ADR-012)."""

from __future__ import annotations

import math

import pytest

from fsad.eval.aggregate import (
    NaNInAggregateError,
    PurposeError,
    UnreportableProvenanceError,
    aggregate_results,
    check_provenance,
    summarise_results,
)

C1, C2 = "1" * 40, "2" * 40


def rec(value, *, dirty=False, exploratory=False, commit=C1, purpose="experiment"):
    return {"image_auroc": value, "git_commit": commit, "git_dirty": dirty,
            "exploratory": exploratory, "purpose": purpose}


def test_clean_records_aggregate_and_are_labelled_reportable():
    out = aggregate_results([rec(0.9), rec(0.8), rec(0.7, commit=C2)], "image_auroc", "mean")
    assert math.isclose(out["value"], 0.8)
    assert out["exploratory"] is False
    assert out["n_exploratory_inputs"] == 0
    assert out["git_commits"] == [C1, C2]
    assert out["n_nan"] == 0 and out["metric"] == "image_auroc"


@pytest.mark.parametrize(
    "bad",
    [rec(0.5, dirty=True), rec(0.5, dirty=None), rec(0.5, exploratory=True)],
    ids=["dirty", "unknown-state", "labelled-exploratory"],
)
def test_one_unclean_record_refuses_the_whole_aggregate(bad):
    records = [rec(0.9), rec(0.8), bad]
    with pytest.raises(UnreportableProvenanceError, match="ADR-012"):
        aggregate_results(records, "image_auroc")
    with pytest.raises(UnreportableProvenanceError):
        summarise_results(records, "image_auroc")


def test_exploratory_flag_permits_and_labels():
    records = [rec(0.9), rec(0.8, dirty=True)]
    out = aggregate_results(records, "image_auroc", "mean", exploratory=True)
    assert out["exploratory"] is True and out["n_exploratory_inputs"] == 1
    summary = summarise_results(records, "image_auroc", exploratory=True)
    assert summary["exploratory"] is True and summary["n_used"] == 2


def test_exploratory_label_applies_even_to_clean_inputs():
    """The caller declared the aggregation exploratory, so it is labelled so."""
    assert aggregate_results([rec(0.9)], "image_auroc", exploratory=True)["exploratory"] is True


@pytest.mark.parametrize("field", ["git_commit", "git_dirty", "exploratory"])
def test_missing_provenance_is_refused_even_when_exploratory(field):
    bad = rec(0.5)
    del bad[field]
    with pytest.raises(UnreportableProvenanceError, match="lack provenance"):
        check_provenance([rec(0.9), bad], exploratory=True)


def test_empty_commit_is_refused():
    with pytest.raises(UnreportableProvenanceError):
        check_provenance([rec(0.9, commit="")], exploratory=True)


def test_nan_rule_still_applies():
    with pytest.raises(NaNInAggregateError):
        aggregate_results([rec(0.9), rec(float("nan"))], "image_auroc")
    out = aggregate_results([rec(0.9), rec(float("nan"))], "image_auroc", allow_nan=True)
    assert out["n_nan"] == 1 and out["exploratory"] is False


def test_missing_metric_and_empty_input():
    with pytest.raises(KeyError):
        aggregate_results([rec(0.9)], "pixel_auroc")
    with pytest.raises(ValueError):
        aggregate_results([], "image_auroc")


# ------------------------------------------------------------- purpose

BOTH = (aggregate_results, summarise_results)


@pytest.mark.parametrize("fn", BOTH)
def test_single_purpose_is_recorded(fn):
    out = fn([rec(0.9), rec(0.8)], "image_auroc")
    assert out["purpose"] == "experiment" and out["purposes"] == {"experiment": 2}
    out = fn([rec(0.9, purpose="sanity_check")], "image_auroc")
    assert out["purpose"] == "sanity_check"


@pytest.mark.parametrize("fn", BOTH)
@pytest.mark.parametrize("purpose", [None, "demo", "Experiment"])
def test_missing_or_unknown_purpose_is_refused_even_when_mixing_is_allowed(fn, purpose):
    bad = rec(0.5, purpose=purpose)
    if purpose is None:
        del bad["purpose"]
    with pytest.raises(PurposeError, match="no known purpose"):
        fn([rec(0.9), bad], "image_auroc", allow_mixed_purposes=True, exploratory=True)


@pytest.mark.parametrize("fn", BOTH)
def test_different_purposes_are_refused_unless_allowed(fn):
    records = [rec(0.9), rec(0.8, purpose="baseline")]
    with pytest.raises(PurposeError, match="different purposes"):
        fn(records, "image_auroc")
    out = fn(records, "image_auroc", allow_mixed_purposes=True)
    assert out["purpose"] == "mixed"                       # never labelled experiment
    assert out["purposes"] == {"baseline": 1, "experiment": 1}


@pytest.mark.parametrize("fn", BOTH)
@pytest.mark.parametrize("check", ["sanity_check", "precision_check"])
def test_checks_never_enter_an_experiment_aggregate(fn, check):
    records = [rec(0.9), rec(0.8), rec(0.99, purpose=check)]
    for kwargs in ({}, {"allow_mixed_purposes": True},
                   {"allow_mixed_purposes": True, "exploratory": True, "allow_nan": True}):
        with pytest.raises(PurposeError, match="never enter an experiment aggregate"):
            fn(records, "image_auroc", **kwargs)


def test_checks_may_be_mixed_with_each_other_when_allowed():
    records = [rec(0.9, purpose="sanity_check"), rec(0.8, purpose="precision_check")]
    with pytest.raises(PurposeError):
        aggregate_results(records, "image_auroc")
    assert aggregate_results(records, "image_auroc", allow_mixed_purposes=True)["purpose"] == "mixed"


def test_provenance_is_checked_before_purpose():
    """A dirty record is refused for its provenance, whatever its purpose."""
    with pytest.raises(UnreportableProvenanceError):
        aggregate_results([rec(0.9, dirty=True, purpose="demo")], "image_auroc")
