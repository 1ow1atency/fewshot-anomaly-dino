#!/usr/bin/env python3
"""Environment steps for the Kaggle notebooks, so the notebooks hold no logic.

    python scripts/kaggle_env.py check-clone --tag run-2026-12-23-precision
    python scripts/kaggle_env.py install-missing
    python scripts/kaggle_env.py report --tag run-2026-12-23-precision \\
        --sweep sweeps/precision_check.yaml
    python scripts/kaggle_env.py restore --from /kaggle/input/<previous-output>/precision_check_outputs.tar.gz

    # Notebook 02: every step of a session, packed into one archive (issue #13)
    python scripts/kaggle_env.py session --tag run-2027-01-02-precision \\
        --sweep sweeps/precision_check.yaml --dataset-dir /kaggle/input \\
        --data-root /tmp/mvtec_data --feature-cache /tmp/fsad-features \\
        --resume-from "" --out-dir /kaggle/working
    python scripts/kaggle_env.py pack --sweep sweeps/precision_check.yaml --out-dir /kaggle/working
    python scripts/kaggle_env.py verify --archive precision_check_outputs.tar.gz

``install-missing`` installs only requirements that are missing or out of
range, with the preinstalled torch, torchvision, numpy, scipy and scikit-learn
pinned so pip cannot replace them; if one of those does not satisfy
requirements.txt it stops instead.

``restore`` with an empty ``--from`` does nothing. Otherwise ``--from`` may be:

- an outputs archive, which is verified against its manifest;
- a folder holding one;
- an unpacked archive;
- a clone saved by notebook 02 before issue #13, which is not verified.

Nothing is ever overwritten.

``session`` packs ``results/sweeps/<name>`` and ``results/manifests`` into
``<out-dir>/<name>_outputs.tar.gz`` at three moments:

- during the sweep;
- at the end;
- on failure.

Kaggle keeps at most 500 output files (ADR-016). The logic lives in
:mod:`fsad.utils.kaggle`, :mod:`fsad.utils.session` and
:mod:`fsad.utils.outputs_archive`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from fsad.sweep.spec import load_sweep
from fsad.utils.kaggle import (
    check_clone,
    environment_report,
    install_plan,
    protected_constraints,
    requirement_status,
    restore_from,
)
from fsad.utils.outputs_archive import OutputsArchiveError, pack_outputs, read_outputs_archive
from fsad.utils.provenance import git_commit, repo_root
from fsad.utils.session import SessionConfig, run_session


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
    s.add_argument("--from", dest="source", default="",
                   help="an outputs archive, a folder holding one, or a saved clone; '' = nothing")
    se = sub.add_parser("session", help="notebook 02: every step, packed into one archive however it ends")
    se.add_argument("--tag", required=True)
    se.add_argument("--sweep", type=Path, required=True)
    se.add_argument("--dataset-dir", type=Path, required=True)
    se.add_argument("--data-root", type=Path, required=True)
    se.add_argument("--feature-cache", type=Path, required=True)
    se.add_argument("--resume-from", default="")
    se.add_argument("--out-dir", type=Path, required=True)
    se.add_argument("--pack-every", type=float, default=60.0,
                    help="seconds between packs while the sweep runs (default 60)")
    pk = sub.add_parser("pack", help="pack a sweep's outputs into <out-dir>/<name>_outputs.tar.gz")
    pk.add_argument("--sweep", type=Path, required=True)
    pk.add_argument("--out-dir", type=Path, required=True)
    pk.add_argument("--reason", default="manual")
    ve = sub.add_parser("verify", help="check an outputs archive against its manifest")
    ve.add_argument("--archive", type=Path, required=True)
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
            try:
                result = restore_from(Path(args.source))
            except (OutputsArchiveError, RuntimeError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 1
            print(f"restore: {result}")
            if not result["verified"]:
                print("restore: warning: this source has no manifest, so its files were not verified")
    elif args.cmd == "session":
        spec = load_sweep(args.sweep)
        cfg = SessionConfig(tag=args.tag, sweep=args.sweep, dataset_dir=args.dataset_dir,
                            data_root=args.data_root, feature_cache=args.feature_cache,
                            resume_from=args.resume_from, out_dir=args.out_dir, pack_every=args.pack_every)
        return run_session(cfg, repo=repo_root(), sweep_name=spec.name, sweep_dir=spec.directory_for(False))
    elif args.cmd == "pack":
        spec = load_sweep(args.sweep)
        m = pack_outputs(repo_root(), spec.directory_for(False), args.out_dir, sweep_name=spec.name,
                         reason=args.reason, extra={"sweep_file": str(args.sweep), "git_commit": git_commit()})
        print(f"packed {m['n_files']} files ({m['total_bytes']} bytes) into {m['archive']}")
    elif args.cmd == "verify":
        try:
            manifest, _ = read_outputs_archive(args.archive)
        except OutputsArchiveError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"{args.archive}: OK, {manifest['n_files']} files match the manifest "
              f"(sweep {manifest['sweep']}, packed {manifest['created_utc']}, reason {manifest['reason']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
