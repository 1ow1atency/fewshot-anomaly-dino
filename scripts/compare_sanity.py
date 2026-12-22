#!/usr/bin/env python3
"""Compare a sanity sweep's results with the pre-registered criterion.

    python scripts/compare_sanity.py --sweep sweeps/sanity_anomalydino_672_dev.yaml   # stage A
    python scripts/compare_sanity.py --sweep sweeps/sanity_anomalydino_448.yaml       # stage B

Reads the criterion from ``docs/sanity_check.md`` (nothing is hard-coded here)
and picks the stage whose ``sweep`` is this sweep's name. It aggregates only
``sanity_check`` results and writes two files to ``results/reports/``:

- ``<sweep name>.md``: PASS / FAIL / INCOMPLETE per metric, per k and per
  category, and the outcome;
- ``<sweep name>.json``: the machine-readable verdict, with the code
  fingerprint at the results' commit. A later stage's sweep names this file in
  ``requires_passed``, and ``scripts/run_sweep.py`` refuses to start unless it
  is a PASS for the same code.

``--explanations FILE`` names the stage's explanations file (convention:
``sweeps/explanations/<sweep name>.yaml``). Each entry claims that one FAIL is
explained by one deviation the criterion registers, and names the controlled
DEV experiment's sweep file. The experiment's results are read from that
sweep's directory, and every rule of docs/sanity_check.md ("Explained
deviations") is checked. A claim that holds turns the value into EXPLAINED
DEVIATION; if all non-passing values are explained, the outcome is PASS WITH
EXPLAINED DEVIATIONS, which also unlocks the next stage. The report records
every claim, its experiment and its result.

The working tree must be clean, or the comparison must be declared
``--exploratory`` (it then reads the sweep's exploratory directory and writes
``<sweep name>-exploratory.*``, which can never gate anything). The logic lives
in :mod:`fsad.eval.sanity`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fsad.eval.sanity import (
    GateError,
    check_passed_report,
    compare,
    load_criterion,
    load_explanations,
    read_results,
    render_report,
    verdict_record,
)
from fsad.sweep.spec import load_sweep
from fsad.utils.provenance import code_fingerprint, repo_root, run_provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--criterion", type=Path, default=Path("docs/sanity_check.md"))
    parser.add_argument("--exploratory", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=Path("results/reports"))
    parser.add_argument("--explanations", type=Path, default=None,
                        help="the stage's explanations file (sweeps/explanations/<sweep>.yaml)")
    args = parser.parse_args(argv)

    provenance = run_provenance(exploratory=args.exploratory)
    spec = load_sweep(args.sweep)
    criterion_path = args.criterion if args.criterion.is_absolute() else repo_root() / args.criterion
    criterion = load_criterion(criterion_path)
    stage = criterion.stage_for_sweep(spec.name)
    results_dir = spec.directory_for(args.exploratory) / "results"
    explanations, experiments, expl_path = [], {}, None
    if args.explanations is not None:
        expl_path = args.explanations if args.explanations.is_absolute() else repo_root() / args.explanations
        explanations = load_explanations(expl_path, criterion, stage)
        for e in explanations:
            if e.experiment_sweep not in experiments:
                exp_spec = load_sweep(e.experiment_sweep)
                experiments[e.experiment_sweep] = read_results(
                    exp_spec.directory_for(args.exploratory) / "results")
    cmp = compare(read_results(results_dir), criterion, stage, exploratory=args.exploratory,
                  explanations=explanations, experiments=experiments)
    report_dir = args.report_dir if args.report_dir.is_absolute() else repo_root() / args.report_dir

    gate = None
    if stage.requires_pass:
        required = criterion.stages[stage.requires_pass]
        gate_path = report_dir / f"{required.sweep}.json"
        commits = cmp.provenance["git_commits"]
        try:
            if len(commits) != 1:
                raise GateError(f"these results come from {len(commits)} commits")
            check_passed_report(gate_path, stage=required.name,
                                fingerprint=lambda: code_fingerprint(commits[0]))
            gate = (f"`{gate_path.name}` is a PASS, and these results ran the same code "
                    "(code fingerprint equal).")
        except GateError as exc:
            gate = f"NOT MET: {exc}"

    report = render_report(cmp, criterion_path=criterion_path, results_dir=results_dir,
                           report_provenance=provenance, gate=gate, explanations_path=expl_path)
    name = spec.name + ("-exploratory" if args.exploratory else "")
    report_dir.mkdir(parents=True, exist_ok=True)
    out = report_dir / f"{name}.md"
    out.write_text(report)
    verdict = verdict_record(cmp, criterion_path=criterion_path, explanations_path=expl_path)
    (report_dir / f"{name}.json").write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    print(f"{stage.name}: {cmp.outcome}: {out}")
    for x in cmp.explanations:
        print(f"  {x['value']} / {x['deviation']}: "
              + ("EXPLAINED DEVIATION" if x["explained"] else f"not explained ({x['reason']})"))
    if gate is not None:
        print(f"required stage {stage.requires_pass}: {gate}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
