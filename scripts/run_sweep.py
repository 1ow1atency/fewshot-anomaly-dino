#!/usr/bin/env python3
"""Run, or resume, a sweep of few-shot runs from a sweep YAML.

    DATA_ROOT=/kaggle/input/mvtec-ad python scripts/run_sweep.py \\
        --sweep sweeps/sanity_anomalydino_448.yaml

    # Validate every run and estimate the cache size; write nothing:
    python scripts/run_sweep.py --sweep sweeps/precision_check.yaml --dry-run

Rerunning the same command after an interruption skips every run whose
results file is complete and runs the rest. Everything a run depends on is in
the sweep file and its base config (CLAUDE.md §3). The working tree must be
clean, or the sweep must be declared ``--exploratory``. The logic lives in
:mod:`fsad.sweep`.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Before anything can import mlflow: silences its import-time "agent hint".
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from fsad.sweep import run_sweep  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--exploratory", action="store_true",
                        help="debug/exploratory sweep: allowed on a dirty tree, labelled exploratory")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate every run and estimate the cache; write nothing")
    args = parser.parse_args(argv)
    out = run_sweep(args.sweep, exploratory=args.exploratory, dry_run=args.dry_run)
    print(f"sweep {out.directory}: {out.n_runs} runs, {out.n_skipped} already done, "
          f"{out.n_executed} run now; estimated peak cache {out.estimate['peak_gb']} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
