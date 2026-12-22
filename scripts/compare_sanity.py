#!/usr/bin/env python3
"""Compare a sanity sweep's results with the pre-registered criterion.

    python scripts/compare_sanity.py --sweep sweeps/sanity_anomalydino_448.yaml

Reads the criterion from ``docs/sanity_check.md`` (nothing is hard-coded here),
aggregates only ``sanity_check`` results, and writes
``results/reports/<sweep name>.md`` with PASS / FAIL / INCOMPLETE per k and
overall, and the per-category table. The working tree must be clean, or the
comparison must be declared ``--exploratory`` (it then reads the sweep's
exploratory directory and writes ``<sweep name>-exploratory.md``). The logic
lives in :mod:`fsad.eval.sanity`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fsad.eval.sanity import compare, load_criterion, read_results, render_report
from fsad.sweep.spec import load_sweep
from fsad.utils.provenance import repo_root, run_provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--criterion", type=Path, default=Path("docs/sanity_check.md"))
    parser.add_argument("--exploratory", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=Path("results/reports"))
    args = parser.parse_args(argv)

    provenance = run_provenance(exploratory=args.exploratory)
    spec = load_sweep(args.sweep)
    criterion_path = args.criterion if args.criterion.is_absolute() else repo_root() / args.criterion
    criterion = load_criterion(criterion_path)
    results_dir = spec.directory_for(args.exploratory) / "results"
    cmp = compare(read_results(results_dir), criterion, exploratory=args.exploratory)
    report = render_report(cmp, criterion_path=criterion_path, results_dir=results_dir,
                           report_provenance=provenance)
    name = spec.name + ("-exploratory" if args.exploratory else "")
    report_dir = args.report_dir if args.report_dir.is_absolute() else repo_root() / args.report_dir
    out = report_dir / f"{name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report)
    print(f"{cmp.outcome}: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
