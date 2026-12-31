#!/usr/bin/env python3
"""Report the precision check: float16 against float32 feature caches (ADR-014, item 9).

    python scripts/compare_precision.py --sweep sweeps/precision_check.yaml

Reads the sweep's results, its progress log and its environment and
data-staging records. Writes ``results/reports/<sweep name>.md`` and ``.json``.

The report holds:

- the float16 minus float32 difference in image AUROC, pixel AUROC and AUPRO
  for each pair of runs, and the maximum absolute difference;
- the per-image score differences;
- run times;
- the GPU and package versions measured on Kaggle;
- what data staging found.

No acceptance criterion is applied, because none was pre-registered: the
report says so. The working tree must be clean, or the comparison must be
declared ``--exploratory``. The logic lives in :mod:`fsad.eval.precision`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fsad.eval.precision import METRICS, compare_precision, staging_summary, timing_summary
from fsad.eval.sanity import read_results
from fsad.sweep.spec import load_sweep
from fsad.utils.provenance import repo_root, run_provenance, sha256_file

_NAMES = {"image_auroc": "image AUROC", "pixel_auroc": "pixel AUROC", "aupro": "AUPRO"}


def _f(x: float | None, digits: int = 6) -> str:
    return "undefined" if x is None else f"{x:.{digits}f}"


def _e(x: float | None) -> str:
    return "undefined" if x is None else f"{x:+.2e}"


def render(cmp: dict, timing: dict, envs: list[dict], staging: list[dict], *, results_dir: str,
           provenance: dict, files: list[dict]) -> str:
    ref, cand, s = cmp["reference"], cmp["candidate"], cmp["summary"]
    lines = [
        f"# Precision check: {cand} against {ref} feature cache",
        "",
        f"Sweep `{cmp['provenance']['sweep']}`, results at commit `{cmp['provenance']['git_commit']}`, "
        f"{s['n_runs']} runs = {s['n_pairs']} pairs ({ref} and {cand} on the same category, k, seed "
        "and supports). Differences are "
        f"**{cand} − {ref}**, on the 0–1 scale of the metrics.",
        "",
        "## Criterion",
        "",
        "**None was pre-registered.** ADR-014 (item 9) planned this check and said what to record: "
        "the difference in per-image scores and in the metrics. It set no threshold. So this report "
        "states the differences and does not call float16 acceptable or not. That decision is the "
        "author's, and no threshold is derived here after the fact.",
        "",
        "## Maximum absolute differences over all pairs",
        "",
        "| Quantity | max abs difference | at | undefined pairs |",
        "|---|---:|---|---:|",
    ]
    for m in METRICS:
        x = s[m]
        at = f"k={x['at']['k']}, seed={x['at']['seed']}" if x["at"] else "-"
        lines.append(f"| {_NAMES[m]} | {_f(x['max_abs_diff'], 9)} | {at} | {x['n_undefined']} |")
    sc = s["score_abs_diff"]
    lines += [f"| per-image anomaly score | {_f(sc['max'], 9)} | k={sc['at']['k']}, seed={sc['at']['seed']} | 0 |",
              "", "## Per pair", "",
              f"| k | seed | image AUROC {ref} | Δ image AUROC | pixel AUROC {ref} | Δ pixel AUROC "
              f"| AUPRO {ref} | Δ AUPRO | max abs Δ score | mean abs Δ score |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in cmp["rows"]:
        lines.append(
            f"| {r['k']} | {r['seed']} | {_f(r['image_auroc'][ref])} | {_e(r['image_auroc']['diff'])} "
            f"| {_f(r['pixel_auroc'][ref])} | {_e(r['pixel_auroc']['diff'])} "
            f"| {_f(r['aupro'][ref])} | {_e(r['aupro']['diff'])} "
            f"| {r['score_abs_diff']['max']:.3e} | {r['score_abs_diff']['mean']:.3e} |")
    lines += ["", "Full-precision values for both variants are in the `.json` file beside this report.", ""]

    lines += ["## Run times (from the progress log)", ""]
    a, p = timing["run_seconds_all"], timing["run_seconds_without_cache_build"]
    lines.append(f"- Sweep, `sweep_start` to `sweep_end`: {timing['sweep_seconds']:.1f} s.")
    lines.append(f"- All {a['n']} runs: min {a['min']:.1f} s, median {a['median']:.1f} s, max {a['max']:.1f} s.")
    if p:
        lines.append(f"- The {p['n']} runs that did not build a feature cache: min {p['min']:.1f} s, "
                     f"median {p['median']:.1f} s, max {p['max']:.1f} s.")
    for b in timing["cache_builds"]:
        lines.append(f"- {b['variant']} k={b['k']} seed={b['seed']} built the {b['variant']} cache: "
                     f"{b['run_seconds']:.1f} s in total, of which feature extraction "
                     f"{b['feature_seconds']:.1f} s.")
    lines += ["", "## Environment (from the environment record)", ""]
    for e in envs:
        gpus = ", ".join(f"{g['name']} ({g['memory_gb']} GB, capability {g['capability']})" for g in e["gpus"])
        lines += [f"- Recorded {e['created_utc']}, tag `{e['git_tag']}`, commit `{e['git_commit']}`.",
                  f"- GPUs: {gpus}.",
                  f"- Python {e['python']}, {e['platform']}; torch {e['torch']['version']}, CUDA build "
                  f"{e['torch']['cuda_build']}, cuDNN {e['torch']['cudnn']}.",
                  "- Packages: " + ", ".join(f"{k} {v}" for k, v in sorted(e["packages"].items())) + "."]
    lines += ["", "## Data staging (from the data-staging record)", ""]
    for st in staging:
        lines += [f"- Source: **{st['source']}** ({st['n_archives_found']} archive(s), "
                  f"{st['n_trees_found']} extracted tree(s) found). Archive size and MD5 check: "
                  f"{st['archive_check_ok']}. Full integrity check: {st['integrity_ok']} "
                  f"(image headers inspected: {st['integrity_inspected_images']}).",
                  f"- {st['started_utc']} to {st['finished_utc']}: {st['seconds']:.0f} s "
                  "(the record's timestamps have one-second resolution).",
                  f"- Unpacked: {st['footprint']['files']} files, {st['footprint']['member_bytes']} bytes.",
                  f"- Free space at `{st['disk']['checked_at']}` before extraction: {st['disk']['free_bytes']} "
                  f"bytes (required: {st['disk']['required_bytes']})."]
        red = st.get("redaction")
        lines.append(f"- **Redacted record:** {red['summary']}" if red else
                     "- The data-staging record is unredacted.")
    lines += ["", "## Provenance", "",
              f"- Inputs: {len(files)} files (the results under `{results_dir}`, the progress log and "
              "the environment and data-staging records), listed with SHA-256 in the `.json`.",
              f"- Written by `scripts/compare_precision.py` at commit {provenance['git_commit']} "
              f"(dirty: {provenance['git_dirty']}, exploratory: {provenance['exploratory']}).", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--exploratory", action="store_true")
    parser.add_argument("--report-dir", type=Path, default=Path("results/reports"))
    args = parser.parse_args(argv)

    provenance = run_provenance(exploratory=args.exploratory)
    spec = load_sweep(args.sweep)
    d = spec.directory_for(args.exploratory)
    results = read_results(d / "results")
    cmp = compare_precision(results, exploratory=args.exploratory)
    progress = [json.loads(line) for line in (d / "progress.jsonl").read_text().splitlines() if line.strip()]
    timing = timing_summary(progress, results)
    env_files = sorted(p for p in (d / "environment").glob("*.json") if not p.name.startswith("data-staging_"))
    staging_files = sorted((d / "environment").glob("data-staging_*.json"))
    envs = [json.loads(p.read_text()) for p in env_files]
    staging = [staging_summary(json.loads(p.read_text())) for p in staging_files]
    root = repo_root()
    inputs = sorted([*(d / "results").rglob("*.json"), d / "progress.jsonl", *env_files, *staging_files])
    files = [{"path": str(p.relative_to(root)), "sha256": sha256_file(p)} for p in inputs]

    name = spec.name + ("-exploratory" if args.exploratory else "")
    report_dir = args.report_dir if args.report_dir.is_absolute() else root / args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    results_dir = str((d / "results").relative_to(root))
    (report_dir / f"{name}.md").write_text(render(cmp, timing, envs, staging, results_dir=results_dir,
                                                  provenance=provenance, files=files))
    record = {**cmp, "timing": timing, "environment": envs, "staging": staging, "inputs": files,
              "report_provenance": provenance}
    (report_dir / f"{name}.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    s = cmp["summary"]
    print(f"{s['n_pairs']} pairs; max abs diff: " + ", ".join(
        f"{m} {_f(s[m]['max_abs_diff'], 9)}" for m in METRICS) + f"; per-image score {s['score_abs_diff']['max']:.3e}")
    print(f"report: {report_dir / (name + '.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
