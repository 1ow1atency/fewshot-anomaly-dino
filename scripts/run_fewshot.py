#!/usr/bin/env python3
"""Run one few-shot configuration end to end and write its results JSON.

    DATA_ROOT=/kaggle/input python scripts/run_fewshot.py \\
        --config configs/fewshot/dinov2_vits14_448.yaml

Everything the run depends on is in the config (CLAUDE.md rule 3). The working
tree must be clean, or the run must be declared ``--exploratory``; exploratory
output is labelled as such and can never back a reported result (CLAUDE.md §1,
ADR-012). The logic lives in :mod:`fsad.pipeline`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fsad.pipeline import run_fewshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--exploratory", action="store_true",
                        help="debug/exploratory run: allowed on a dirty tree, labelled exploratory")
    args = parser.parse_args(argv)
    path = run_fewshot(args.config, exploratory=args.exploratory)
    print(f"results: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
