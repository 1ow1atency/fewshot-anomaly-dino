#!/usr/bin/env python3
"""Download MVTec AD from MVTec's server, verify it, and unpack it.

For the Kaggle fetch notebook; never run it to put the dataset on a development
machine. Accept MVTec's licence terms on their website first:

    python scripts/fetch_mvtec.py --data-root /tmp/mvtec_scratch \\
        --work-dir /tmp/mvtec_download --keep-archive --mvtec-licence-accepted yes \\
        --json-out /kaggle/working/mvtec_data/fetch_report.json

The server's ETag and size must match docs/datasets.md, the archive's MD5 must
match the ETag, and an existing dataset directory is never overwritten. Then
run scripts/check_datasets.py on the result. On Kaggle the extracted tree stays
in scratch and only the kept archive is saved, by ``stage_mvtec.py
save-archive``: Kaggle keeps at most 500 output files (ADR-016). The logic
lives in :mod:`fsad.data.fetch`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fsad.data.fetch import FetchError, fetch_mvtec
from fsad.utils.provenance import git_commit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-root", type=Path, required=True,
                        help="directory that will hold mvtec_anomaly_detection/ (DATA_ROOT)")
    parser.add_argument("--work-dir", type=Path, required=True,
                        help="where the 5.26 GB archive is downloaded; deleted after unless --keep-archive")
    parser.add_argument("--mvtec-licence-accepted", choices=("yes", "no"), required=True,
                        help="'yes' only once you accepted MVTec's terms (CC BY-NC-SA 4.0) on their website")
    parser.add_argument("--keep-archive", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    last = [-1]

    def progress(done: int, total: int) -> None:
        pct = int(100 * done / total)
        if pct >= last[0] + 5:
            last[0] = pct
            print(f"  {pct:3d}% ({done / 1e9:.2f} of {total / 1e9:.2f} GB)", flush=True)

    try:
        report = fetch_mvtec(args.data_root, work_dir=args.work_dir,
                             accepted_licence=args.mvtec_licence_accepted == "yes",
                             keep_archive=args.keep_archive, progress=progress)
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report["git_commit"] = git_commit()
    print(f"MVTec AD unpacked into {report['target']}")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
