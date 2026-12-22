"""What a run is for: the ``purpose`` label of every config and results file.

- ``experiment``: a cell of the research plan. Only these back the plan's
  hypotheses.
- ``baseline``: a reference method outside the plan's factors, e.g. the
  PatchCore-faithful WideResNet scoring (ADR-014).
- ``sanity_check``: a reproduction of a published setting, run to check our
  implementation against someone else's numbers (``anomalydino_default*``).
  It may use AnomalyDINO's slice-based support selection, and nothing else may
  (ADR-011 amendment).
- ``precision_check``: the float32 counterpart of a float16 run (ADR-014,
  item 9).

The label is kept in a module of its own, with no heavy imports, so that the
pipeline, the support sampler and the aggregation code can all check it.
"""

from __future__ import annotations

__all__ = ["CHECK_PURPOSES", "PURPOSES", "validate_purpose"]

PURPOSES: tuple[str, ...] = ("experiment", "baseline", "sanity_check", "precision_check")

#: Runs that check the implementation rather than answer a research question.
#: Their records never enter an aggregate together with experiment records
#: (``fsad.eval.aggregate``), with or without ``allow_mixed_purposes``.
CHECK_PURPOSES: frozenset[str] = frozenset({"sanity_check", "precision_check"})


def validate_purpose(purpose: object) -> str:
    """Return ``purpose`` if it is one of :data:`PURPOSES`, else raise ValueError."""
    if not isinstance(purpose, str) or purpose not in PURPOSES:
        raise ValueError(f"purpose must be one of {PURPOSES}, got {purpose!r}")
    return purpose
