#!/usr/bin/env python3
"""Carry MVTec AD between the Kaggle notebooks as one verified archive.

Kaggle keeps at most 500 files of a notebook's output, so the extracted tree
cannot be saved (ADR-016). Notebook 01 saves the archive; notebook 02 unpacks
it again:

    # notebook 01, after fetch_mvtec.py --keep-archive and a passing
    # check_datasets.py --inspect-images on the tree extracted in scratch:
    python scripts/stage_mvtec.py save-archive \\
        --archive /tmp/mvtec_download/mvtec_anomaly_detection.tar.xz \\
        --integrity-report /kaggle/working/mvtec_data/integrity_report.json \\
        --out-dir /kaggle/working/mvtec_data \\
        --json-out /kaggle/working/mvtec_data/save_report.json

    # notebook 02: find, verify, check disk, extract, check, then DATA_ROOT=/tmp/mvtec_data
    python scripts/stage_mvtec.py prepare --search /kaggle/input \\
        --data-root /tmp/mvtec_data --sweep sweeps/precision_check.yaml

``prepare`` writes its report even when it fails, with the error in it. With
``--sweep``, the report goes to the sweep directory's ``environment/`` folder,
next to the session's environment record. The logic lives in
:mod:`fsad.data.stage`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from fsad.data.stage import StageError, save_archive, stage_mvtec
from fsad.sweep.spec import load_sweep
from fsad.utils.provenance import git_commit, utc_now_iso


def _write(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"report: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("save-archive", help="notebook 01: move the verified archive into the output")
    s.add_argument("--archive", type=Path, required=True)
    s.add_argument("--integrity-report", type=Path, required=True,
                   help="check_datasets.py --json-out of the tree extracted from this archive")
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--json-out", type=Path, required=True)
    p = sub.add_parser("prepare", help="notebook 02: stage a verified tree under --data-root")
    p.add_argument("--search", type=Path, required=True, help="where the attached dataset is mounted")
    p.add_argument("--data-root", type=Path, required=True,
                   help="scratch directory that becomes DATA_ROOT; never saved")
    p.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--json-out", type=Path)
    where.add_argument("--sweep", type=Path,
                       help="write to <sweep directory>/environment/data-staging_<utc>.json")
    args = parser.parse_args(argv)

    if args.cmd == "save-archive":
        try:
            report = save_archive(args.archive, args.out_dir, integrity_report=args.integrity_report)
        except StageError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        report["git_commit"] = git_commit()
        print(f"verified archive saved: {report['archive']}")
        _write(args.json_out, report)
        return 0

    subdir = yaml.safe_load(args.config.read_text())["data"]["mvtec"]["subdir"]
    out = args.json_out
    if out is None:
        stamp = utc_now_iso().replace(":", "").replace("+0000", "Z")
        out = load_sweep(args.sweep).directory_for(False) / "environment" / f"data-staging_{stamp}.json"
    try:
        report = stage_mvtec(args.search, args.data_root, subdir=subdir)
        code = 0
    except StageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        report = {**exc.report, "ok": False, "error": str(exc)}
        code = 1
    report["git_commit"] = git_commit()
    if code == 0:
        print(f"MVTec AD staged from {report['source']} {report['source_path']} at {report['dataset']}; "
              f"set DATA_ROOT={args.data_root}")
    _write(out, report)
    return code


if __name__ == "__main__":
    sys.exit(main())
