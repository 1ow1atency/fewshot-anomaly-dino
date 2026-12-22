#!/usr/bin/env python3
"""Environment steps for the Kaggle notebooks, so the notebooks hold no logic.

    python scripts/kaggle_env.py check-clone --tag run-2026-12-23-precision
    python scripts/kaggle_env.py install-missing
    python scripts/kaggle_env.py report --tag run-2026-12-23-precision \\
        --sweep sweeps/precision_check.yaml
    python scripts/kaggle_env.py restore --from /kaggle/input/<previous-output>/fewshot-anomaly-dino

``install-missing`` installs only requirements that are missing or out of
range, with the preinstalled torch, torchvision, numpy, scipy and scikit-learn
pinned so pip cannot replace them; if one of those does not satisfy
requirements.txt it stops instead. ``restore`` with an empty ``--from`` does
nothing. The logic lives in :mod:`fsad.utils.kaggle`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from fsad.utils.kaggle import (
    check_clone,
    environment_report,
    install_plan,
    protected_constraints,
    requirement_status,
    restore_outputs,
)
from fsad.sweep.spec import load_sweep
from fsad.utils.provenance import repo_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check-clone")
    c.add_argument("--tag", required=True)
    i = sub.add_parser("install-missing")
    i.add_argument("--requirements", type=Path, default=repo_root() / "requirements.txt")
    i.add_argument("--dry-run", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--tag", default=None)
    where = r.add_mutually_exclusive_group(required=True)
    where.add_argument("--json-out", type=Path)
    where.add_argument("--sweep", type=Path,
                       help="write to <sweep directory>/environment/<utc>.json, one file per session")
    s = sub.add_parser("restore")
    s.add_argument("--from", dest="source", default="")
    args = parser.parse_args(argv)

    if args.cmd == "check-clone":
        print(f"clone OK: tag {args.tag} at {check_clone(args.tag)}, tree clean")
    elif args.cmd == "install-missing":
        statuses = requirement_status(args.requirements)
        for st in statuses:
            print(f"  {st.name:24s} installed {st.installed or '-':16s} wants {st.spec:12s} "
                  f"{'ok' if st.satisfied else 'NEEDED'}")
        to_install, problems = install_plan(statuses)
        if problems:
            print("error: " + "; ".join(problems), file=sys.stderr)
            return 1
        if not to_install:
            print("nothing to install")
        elif args.dry_run:
            print("would install: " + " ".join(to_install))
        else:
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
                fh.write("\n".join(protected_constraints(statuses)) + "\n")
            subprocess.run([sys.executable, "-m", "pip", "install", "-c", fh.name, *to_install], check=True)
    elif args.cmd == "report":
        report = environment_report(args.tag)
        out = args.json_out
        if out is None:
            stamp = report["created_utc"].replace(":", "").replace("+0000", "Z")
            out = load_sweep(args.sweep).directory_for(False) / "environment" / f"{stamp}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(f"environment record: {out}")
        print(json.dumps(report, indent=2, sort_keys=True))
    elif args.cmd == "restore":
        if not args.source:
            print("restore: no previous output given; starting fresh")
        else:
            print(f"restore: {restore_outputs(Path(args.source))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
