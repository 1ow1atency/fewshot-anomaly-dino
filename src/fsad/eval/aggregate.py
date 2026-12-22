"""Aggregation of headline metrics, with mandatory NaN accounting.

The metrics in :mod:`fsad.eval.metrics` return ``nan`` when a quantity is
undefined — a category with no anomalous pixel, a draw where a metric cannot be
formed — so that one degenerate cell cannot abort a sweep of thousands. That
design is only safe if the ``nan`` is impossible to lose later, and the obvious
way to lose it is to average it away: ``numpy.nanmean`` silently drops it, and
plain ``numpy.mean`` silently poisons the whole result.

So aggregation goes through here. Every function in this module:

1. **counts** the ``nan`` values,
2. **raises** :class:`NaNInAggregateError` if there are any, and
3. only proceeds when the caller passes ``allow_nan=True``, in which case the
   count travels with the number and is written into the results file beside it.

Per rule 1 of ``CLAUDE.md``, a number whose provenance is incomplete does not get
written down, and "mean over 30 draws" is not the same number as "mean over the
27 draws that produced a value". The second is publishable; the first, reported
as the first, is not.

Provenance (ADR-012)
--------------------
:func:`aggregate_results` and :func:`summarise_results` aggregate *records*:
parsed results files or manifests, each carrying ``git_commit``, ``git_dirty``
and ``exploratory``. They refuse any record that came from a tree that was not
provably clean (``git_dirty`` not ``False``) or that is labelled exploratory,
unless the caller passes ``exploratory=True``. The output is then labelled
``"exploratory": true`` and may never back a reported result. A record with no
commit, or no ``git_dirty`` field, is always refused: missing provenance is not
an exploratory result but an unusable one. :func:`aggregate` and
:func:`summarise` remain the primitives on bare numbers. Reported numbers come
from results files, so they go through the record functions.

Purpose
-------
Every results file carries a ``purpose`` (:mod:`fsad.utils.purpose`). The record
functions also check it, through :func:`check_purposes`:

- every record must carry a known ``purpose``, or it is refused;
- records with different purposes are refused unless the caller passes
  ``allow_mixed_purposes=True``, and the output is then labelled
  ``"purpose": "mixed"``, never ``"experiment"``;
- ``sanity_check`` and ``precision_check`` records never share an aggregate with
  ``experiment`` records. ``allow_mixed_purposes`` does not lift this.

So an aggregate labelled ``"purpose": "experiment"`` holds experiment records
only. A sanity check exists to compare our implementation with published
numbers, and a precision check to measure the float16 cache. Neither is a draw
of the research plan, and pooling them with draws would change the number being
reported.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from fsad.utils.purpose import CHECK_PURPOSES, PURPOSES

__all__ = [
    "NaNInAggregateError",
    "PurposeError",
    "UnreportableProvenanceError",
    "Aggregate",
    "Summary",
    "aggregate",
    "aggregate_results",
    "check_provenance",
    "check_purposes",
    "summarise",
    "summarise_results",
    "STATISTICS",
]


class NaNInAggregateError(ValueError):
    """Raised when values to aggregate contain ``nan`` and ``allow_nan`` is False.

    A ``ValueError`` subclass so existing input validation still catches it, but
    its own type so a caller that genuinely expects gaps can be precise about
    what it is tolerating.
    """


#: Supported statistics. ``nan``-aware variants are not offered on purpose: the
#: point of this module is that dropping a ``nan`` is a decision the caller
#: makes explicitly, not a function they can reach for by accident.
STATISTICS: dict[str, Callable[[np.ndarray], float]] = {
    "mean": lambda a: float(np.mean(a)),
    "median": lambda a: float(np.median(a)),
    "min": lambda a: float(np.min(a)),
    "max": lambda a: float(np.max(a)),
    "std": lambda a: float(np.std(a, ddof=1)) if a.size > 1 else 0.0,
}


def _finite_and_counts(
    values: npt.ArrayLike, *, name: str, allow_nan: bool
) -> tuple[np.ndarray, int, int]:
    """Validate, count NaNs, and return the finite subset.

    Returns ``(finite_values, n_nan, n_total)``.
    """
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n_total = int(arr.size)
    if n_total == 0:
        raise ValueError(f"{name} is empty; there is nothing to aggregate")

    nan_mask = np.isnan(arr)
    n_nan = int(nan_mask.sum())

    # Infinities are never a legitimate metric value and are not a gap to be
    # tolerated, so allow_nan does not cover them.
    n_inf = int(np.isinf(arr).sum())
    if n_inf:
        raise ValueError(
            f"{name} contains {n_inf} infinite value(s); no metric in this "
            "project can be infinite, so this is a bug upstream rather than a "
            "gap to tolerate"
        )

    if n_nan and not allow_nan:
        raise NaNInAggregateError(
            f"{name} contains {n_nan} nan value(s) out of {n_total}. Aggregating "
            "would hide them. Either fix the upstream cause, or pass "
            "allow_nan=True to aggregate over the "
            f"{n_total - n_nan} value(s) that are defined — the nan count is "
            "then recorded next to the result and must be reported with it."
        )

    return arr[~nan_mask], n_nan, n_total


@dataclass(frozen=True)
class Aggregate:
    """One aggregated number, inseparable from its NaN accounting."""

    value: float
    statistic: str
    n_used: int
    """How many values the statistic was actually computed over."""
    n_nan: int
    """How many values were ``nan`` and therefore excluded."""
    n_total: int
    """How many values were supplied."""

    @property
    def is_complete(self) -> bool:
        """True when every supplied value contributed."""
        return self.n_nan == 0

    def as_dict(self) -> dict[str, Any]:
        """Serialisable form. ``n_nan`` is always present, including when zero.

        Always emitting it means a reader of a results file never has to wonder
        whether the field was omitted because it was zero or because whoever
        wrote the file forgot.
        """
        return asdict(self)

    def __str__(self) -> str:
        if self.is_complete:
            return f"{self.value:.6g} (n={self.n_used})"
        return f"{self.value:.6g} (n={self.n_used}, {self.n_nan} nan of {self.n_total})"


def aggregate(
    values: npt.ArrayLike,
    statistic: str = "median",
    *,
    allow_nan: bool = False,
    name: str = "values",
) -> Aggregate:
    """Aggregate headline metric values, refusing to hide ``nan``.

    Args:
        values: The per-cell metric values, for example image AUROC over draws.
        statistic: One of :data:`STATISTICS`. Defaults to ``"median"``, which is
            what ``docs/research_plan.md`` §3.2 aggregates across categories.
        allow_nan: When False (default), any ``nan`` raises
            :class:`NaNInAggregateError`. When True, ``nan`` values are excluded
            and counted, and the count is carried in the result.
        name: Used in error messages, e.g. ``"image_auroc over draws"``.

    Returns:
        An :class:`Aggregate` carrying the value and the ``nan`` count.

    Raises:
        NaNInAggregateError: ``nan`` present and ``allow_nan`` is False.
        ValueError: empty input, unknown statistic, or an infinite value.

    If *every* value is ``nan`` and ``allow_nan=True``, the result is ``nan``
    with ``n_used=0``: there is genuinely nothing to report, and saying so is
    better than inventing a number or raising, which would be indistinguishable
    from the case this flag exists to permit.
    """
    if statistic not in STATISTICS:
        raise ValueError(
            f"unknown statistic {statistic!r}; expected one of "
            f"{sorted(STATISTICS)}"
        )

    finite, n_nan, n_total = _finite_and_counts(values, name=name, allow_nan=allow_nan)

    if finite.size == 0:
        return Aggregate(
            value=float("nan"),
            statistic=statistic,
            n_used=0,
            n_nan=n_nan,
            n_total=n_total,
        )

    return Aggregate(
        value=STATISTICS[statistic](finite),
        statistic=statistic,
        n_used=int(finite.size),
        n_nan=n_nan,
        n_total=n_total,
    )


@dataclass(frozen=True)
class Summary:
    """The full distribution summary required by research plan §3.2."""

    mean: float
    std: float
    min: float
    q1: float
    median: float
    q3: float
    max: float
    iqr: float
    spread: float
    """``max - min``: the best-worst spread over draws."""
    n_used: int
    n_nan: int
    n_total: int

    @property
    def is_complete(self) -> bool:
        return self.n_nan == 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarise(
    values: npt.ArrayLike,
    *,
    allow_nan: bool = False,
    name: str = "values",
) -> Summary:
    """Full distribution summary over draws, with the same ``nan`` contract.

    Reports mean, std, min, Q1, median, Q3, max, IQR and best-worst spread, which
    is the set ``docs/research_plan.md`` §3.2 requires for each
    (category, k, strategy, configuration) cell.

    The spread is reported because RQ1 is about *variance*, not just central
    tendency. Note that identifying *which* draw was best needs test labels and
    is oracle information: the spread may be quoted as an upper bound on what
    support selection could achieve, never used to choose a support set.

    Quartiles use numpy's default linear interpolation. With the planned 30 draws
    Q1 and Q3 fall between samples, so the convention matters for exact
    reproduction and is stated here rather than left implicit.
    """
    finite, n_nan, n_total = _finite_and_counts(values, name=name, allow_nan=allow_nan)

    if finite.size == 0:
        nan = float("nan")
        return Summary(
            mean=nan, std=nan, min=nan, q1=nan, median=nan, q3=nan, max=nan,
            iqr=nan, spread=nan, n_used=0, n_nan=n_nan, n_total=n_total,
        )

    q1, median, q3 = (float(x) for x in np.percentile(finite, [25, 50, 75]))
    return Summary(
        mean=float(np.mean(finite)),
        std=float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
        min=float(np.min(finite)),
        q1=q1,
        median=median,
        q3=q3,
        max=float(np.max(finite)),
        iqr=q3 - q1,
        spread=float(np.max(finite) - np.min(finite)),
        n_used=int(finite.size),
        n_nan=n_nan,
        n_total=n_total,
    )


# ------------------------------------------------------------- provenance

class UnreportableProvenanceError(ValueError):
    """Inputs whose provenance cannot back a reported result (ADR-012)."""


_PROVENANCE_FIELDS = ("git_commit", "git_dirty", "exploratory")


def check_provenance(
    records: Iterable[Mapping[str, Any]], *, exploratory: bool = False, name: str = "inputs"
) -> dict[str, Any]:
    """Refuse records that cannot back a reported result, unless exploratory.

    Returns the provenance block to write beside the aggregate:
    ``exploratory`` (the label), ``n_records``, ``n_exploratory_inputs`` (records
    that were dirty, of unknown state, or labelled exploratory), and the sorted
    ``git_commits`` involved.

    Raises:
        UnreportableProvenanceError: a record lacks provenance (always), or is
            not clean and ``exploratory`` is False.
    """
    records = list(records)
    if not records:
        raise ValueError(f"{name} is empty; there is nothing to aggregate")

    missing = [i for i, r in enumerate(records) if any(f not in r for f in _PROVENANCE_FIELDS)
               or not r.get("git_commit")]
    if missing:
        raise UnreportableProvenanceError(
            f"{len(missing)} of {len(records)} {name} lack provenance (first at index "
            f"{missing[0]}); every record needs {list(_PROVENANCE_FIELDS)} and a "
            "non-empty git_commit (CLAUDE.md rule 1). This is refused even for "
            "exploratory aggregation."
        )

    not_clean = [i for i, r in enumerate(records)
                 if r["git_dirty"] is not False or r["exploratory"] is not False]
    if not_clean and not exploratory:
        raise UnreportableProvenanceError(
            f"{len(not_clean)} of {len(records)} {name} come from a working tree "
            "that was dirty or of unknown state, or are labelled exploratory "
            f"(first at index {not_clean[0]}). Such output may never back a "
            "reported result (ADR-012): rerun from a clean checkout. For debug "
            "work, pass exploratory=True; the aggregate is then labelled exploratory."
        )

    return {
        "exploratory": bool(exploratory),
        "n_records": len(records),
        "n_exploratory_inputs": len(not_clean),
        "git_commits": sorted({str(r["git_commit"]) for r in records}),
    }


class PurposeError(ValueError):
    """Records whose ``purpose`` labels may not be aggregated together."""


def check_purposes(
    records: Iterable[Mapping[str, Any]], *, allow_mixed_purposes: bool = False,
    name: str = "inputs",
) -> dict[str, Any]:
    """Refuse records whose purposes may not share an aggregate.

    Returns the block written beside the aggregate: ``purpose`` (the single
    purpose of all records, or ``"mixed"``) and ``purposes``, the count of
    records per purpose.

    Raises:
        PurposeError: a record has no known ``purpose`` (always); experiment
            records are mixed with sanity_check or precision_check records
            (always); or the records have more than one purpose and
            ``allow_mixed_purposes`` is False.
    """
    records = list(records)
    if not records:
        raise ValueError(f"{name} is empty; there is nothing to aggregate")
    bad = [i for i, r in enumerate(records) if r.get("purpose") not in PURPOSES]
    if bad:
        raise PurposeError(
            f"{len(bad)} of {len(records)} {name} have no known purpose (first at "
            f"index {bad[0]}: {records[bad[0]].get('purpose')!r}); every record "
            f"needs one of {PURPOSES}. This is refused even with allow_mixed_purposes."
        )
    counts: dict[str, int] = {}
    for r in records:
        counts[r["purpose"]] = counts.get(r["purpose"], 0) + 1
    checks = sorted(CHECK_PURPOSES & set(counts))
    if "experiment" in counts and checks:
        raise PurposeError(
            f"{name} mix experiment records with {checks} records ({counts}). "
            "Sanity and precision checks are not draws of the research plan and "
            "never enter an experiment aggregate; allow_mixed_purposes does not "
            "change this."
        )
    if len(counts) > 1 and not allow_mixed_purposes:
        raise PurposeError(
            f"{name} have different purposes ({counts}). Aggregate each purpose "
            "separately, or pass allow_mixed_purposes=True; the aggregate is then "
            "labelled purpose 'mixed'."
        )
    return {
        "purpose": next(iter(counts)) if len(counts) == 1 else "mixed",
        "purposes": dict(sorted(counts.items())),
    }


def _metric_values(records: Sequence[Mapping[str, Any]], metric: str) -> list[float]:
    absent = [i for i, r in enumerate(records) if metric not in r]
    if absent:
        raise KeyError(f"metric {metric!r} missing from {len(absent)} record(s), first at index {absent[0]}")
    return [r[metric] for r in records]


def aggregate_results(
    records: Iterable[Mapping[str, Any]],
    metric: str,
    statistic: str = "median",
    *,
    exploratory: bool = False,
    allow_nan: bool = False,
    allow_mixed_purposes: bool = False,
) -> dict[str, Any]:
    """Aggregate ``metric`` over result records, checking provenance first.

    Returns :meth:`Aggregate.as_dict` merged with the provenance block from
    :func:`check_provenance` and the purpose block from :func:`check_purposes`,
    so ``exploratory``, ``purpose`` and ``n_nan`` are always in what gets written
    to the results file.
    """
    records = list(records)
    provenance = check_provenance(records, exploratory=exploratory, name=f"{metric} records")
    purposes = check_purposes(records, allow_mixed_purposes=allow_mixed_purposes,
                              name=f"{metric} records")
    agg = aggregate(_metric_values(records, metric), statistic, allow_nan=allow_nan, name=metric)
    return {"metric": metric, **agg.as_dict(), **provenance, **purposes}


def summarise_results(
    records: Iterable[Mapping[str, Any]],
    metric: str,
    *,
    exploratory: bool = False,
    allow_nan: bool = False,
    allow_mixed_purposes: bool = False,
) -> dict[str, Any]:
    """:func:`summarise` over result records, with the same provenance and
    purpose rules as :func:`aggregate_results`."""
    records = list(records)
    provenance = check_provenance(records, exploratory=exploratory, name=f"{metric} records")
    purposes = check_purposes(records, allow_mixed_purposes=allow_mixed_purposes,
                              name=f"{metric} records")
    summary = summarise(_metric_values(records, metric), allow_nan=allow_nan, name=metric)
    return {"metric": metric, **summary.as_dict(), **provenance, **purposes}
