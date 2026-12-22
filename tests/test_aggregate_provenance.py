"""Reporting refuses dirty-tree and exploratory inputs by default (ADR-012)."""

from __future__ import annotations

import math

import pytest

from fsad.eval.aggregate import (
    NaNInAggregateError,
    UnreportableProvenanceError,
    aggregate_results,
    check_provenance,
    summarise_results,
)

C1, C2 = "1" * 40, "2" * 40


def rec(value, *, dirty=False, exploratory=False, commit=C1):
    return {"image_auroc": value, "git_commit": commit, "git_dirty": dirty, "exploratory": exploratory}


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
