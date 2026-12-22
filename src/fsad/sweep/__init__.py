"""Sweeps: a grid of few-shot runs from one YAML file, run resumably.

- :mod:`fsad.sweep.spec`: the sweep file's schema and its expansion into runs.
- :mod:`fsad.sweep.disk`: the feature-cache size estimate and disk usage.
- :mod:`fsad.sweep.runner`: validation, resume, execution, progress log.
- :mod:`fsad.sweep.tracking`: optional MLflow mirror of the results files.
"""

from fsad.sweep.runner import SweepError, SweepGateError, SweepOutcome, run_sweep
from fsad.sweep.spec import SweepSpec, expand, load_sweep

__all__ = ["SweepError", "SweepGateError", "SweepOutcome", "SweepSpec", "expand", "load_sweep", "run_sweep"]
