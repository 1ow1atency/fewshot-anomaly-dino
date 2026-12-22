#!/usr/bin/env python3
"""Check local dataset copies against the counts in ``docs/datasets.md``.

Downloads nothing. Reads dataset locations from ``configs/data.yaml`` relative
to the ``DATA_ROOT`` environment variable, and exits non-zero if any check
fails, so it can gate a notebook or a CI job.

    DATA_ROOT=/kaggle/input python scripts/check_datasets.py --dataset all \\
        --json-out results/integrity.json

    # Optionally verify the MVTec archive before extracting it:
    python scripts/check_datasets.py --dataset none \\
        --mvtec-archive /path/to/mvtec_anomaly_detection.tar.xz

The JSON report records the config, its SHA-256 and the git commit alongside the
outcome, so the check that preceded a run can be attached to that run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from fsad.data.integrity import check_mvtec, check_visa, verify_mvtec_archive
from fsad.data.samples import DataRootError, dataset_root
from fsad.utils.provenance import git_commit, sha256_file, utc_now_iso


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--dataset", choices=("mvtec", "visa", "all", "none"), default="all")
    parser.add_argument("--categories", nargs="+", default=None,
                        help="restrict to these categories (single dataset only)")
    parser.add_argument("--inspect-images", action="store_true",
                        help="also read image headers: sizes, channels, mask/image agreement")
    parser.add_argument("--mvtec-archive", type=Path, default=None,
                        help="verify this mvtec_anomaly_detection.tar.xz by size and MD5")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.categories and args.dataset not in ("mvtec", "visa"):
        parser.error("--categories needs --dataset mvtec or --dataset visa")

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)["data"]

    reports = []
    try:
        if args.dataset in ("mvtec", "all"):
            reports.append(check_mvtec(
                dataset_root(cfg["mvtec"]["subdir"]),
                categories=args.categories, inspect_images=args.inspect_images,
            ))
        if args.dataset in ("visa", "all"):
            reports.append(check_visa(
                dataset_root(cfg["visa"]["subdir"]),
                cfg["visa"]["split_csv"],
                expected_sha256=cfg["visa"]["split_csv_sha256"],
                categories=args.categories, inspect_images=args.inspect_images,
            ))
    except DataRootError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.mvtec_archive is not None:
        reports.append(verify_mvtec_archive(args.mvtec_archive))

    if not reports:
        parser.error("nothing to check")

    for report in reports:
        print(report.summary())

    ok = all(r.ok for r in reports)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({
            "ok": ok,
            "config_path": str(args.config),
            "config_sha256": sha256_file(args.config),
            "git_commit": git_commit(),
            "created_utc": utc_now_iso(),
            "reports": [r.to_dict() for r in reports],
        }, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
