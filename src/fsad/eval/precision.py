"""The precision check: what the float16 feature cache changes (ADR-014, item 9).

The precision sweep (``sweeps/precision_check.yaml``) runs the reference
configuration twice per (category, k, seed): once with a float32 feature cache
and once with float16. The two runs differ only in ``features.cache_dtype``:
same supports, same test images, same everything else.

:func:`compare_precision` pairs them and reports, for each pair:

- the float16 minus float32 difference in image AUROC, pixel AUROC and AUPRO;
- the largest and the mean absolute difference in per-image anomaly scores,
  which use no labels.

It also gives the largest absolute difference of each over all pairs.

**No acceptance criterion is applied.** ADR-014 pre-registered what to record,
not a threshold, so the report states the differences and says that no
criterion was pre-registered. An undefined metric (``null`` in a results file)
makes that pair's difference undefined: it is counted and listed, never
skipped.

**Pairing is strict.** Every run must have its partner, and the two must agree
on supports, test images and configuration (apart from the dtype), and come
from the same commit. Dirty or exploratory results are refused unless the
comparison is itself exploratory (ADR-012).
"""

from __future__ import annotations

import copy
import statistics
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence

__all__ = ["METRICS", "PrecisionCompareError", "compare_precision", "staging_summary", "timing_summary"]

METRICS = ("image_auroc", "pixel_auroc", "aupro")


class PrecisionCompareError(ValueError):
    """The results cannot be paired into a valid float16/float32 comparison."""


def _key(r: Mapping[str, Any]) -> tuple[str, str, int, int]:
    return (r["dataset"], r["category"], int(r["k"]), int(r["seed"]))


def _config_without_dtype(r: Mapping[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(dict(r["config"]))
    cfg["features"].pop("cache_dtype", None)
    return cfg


def _pairs(results: Iterable[Mapping[str, Any]], reference: str, candidate: str,
           exploratory: bool) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    by_variant: dict[str, dict[tuple, Mapping[str, Any]]] = {reference: {}, candidate: {}}
    for r in results:
        name = f"{r.get('category')}/{r.get('sweep', {}).get('variant')}/k{r.get('k')}_seed{r.get('seed')}"
        if r.get("purpose") != "precision_check":
            raise PrecisionCompareError(f"{name}: purpose {r.get('purpose')!r}, not 'precision_check'")
        if not exploratory and (r.get("exploratory") is not False or r.get("git_dirty") is not False):
            raise PrecisionCompareError(
                f"{name}: exploratory={r.get('exploratory')!r}, git_dirty={r.get('git_dirty')!r}; such "
                "results never back a reported number (ADR-012)")
        variant = (r.get("sweep") or {}).get("variant")
        if variant not in by_variant:
            raise PrecisionCompareError(f"{name}: variant {variant!r} is neither {reference!r} nor {candidate!r}")
        if r["config"]["features"].get("cache_dtype") != variant:
            raise PrecisionCompareError(f"{name}: cache_dtype {r['config']['features'].get('cache_dtype')!r} "
                                        f"does not match its variant {variant!r}")
        if _key(r) in by_variant[variant]:
            raise PrecisionCompareError(f"{name}: appears twice")
        by_variant[variant][_key(r)] = r
    ref, cand = by_variant[reference], by_variant[candidate]
    if not ref:
        raise PrecisionCompareError("no results")
    unpaired = sorted(set(ref) ^ set(cand))
    if unpaired:
        raise PrecisionCompareError(f"{len(unpaired)} run(s) without a partner, e.g. {unpaired[0]}")
    commits = {r["git_commit"] for r in (*ref.values(), *cand.values())}
    if len(commits) != 1:
        raise PrecisionCompareError(f"the results come from {len(commits)} commits: {sorted(commits)}")
    pairs = []
    for key in sorted(ref):
        a, b = ref[key], cand[key]
        if a["support_sha256"] != b["support_sha256"]:
            raise PrecisionCompareError(f"{key}: the two runs used different supports")
        if [p["relpath"] for p in a["per_image"]] != [p["relpath"] for p in b["per_image"]]:
            raise PrecisionCompareError(f"{key}: the two runs scored different test images")
        if _config_without_dtype(a) != _config_without_dtype(b):
            raise PrecisionCompareError(f"{key}: the configs differ in more than features.cache_dtype")
        pairs.append((a, b))
    return pairs


def compare_precision(results: Iterable[Mapping[str, Any]], *, reference: str = "float32",
                      candidate: str = "float16", exploratory: bool = False) -> dict[str, Any]:
    """Pair the runs and compute the differences (``candidate - reference``)."""
    pairs = _pairs(list(results), reference, candidate, exploratory)
    rows = []
    for a, b in pairs:
        row: dict[str, Any] = {"dataset": a["dataset"], "category": a["category"], "k": a["k"],
                               "seed": a["seed"], "n_test": len(a["per_image"])}
        for m in METRICS:
            va, vb = a["metrics"].get(m), b["metrics"].get(m)
            row[m] = {reference: va, candidate: vb,
                      "diff": None if va is None or vb is None else vb - va}
        diffs = [abs(pb["score"] - pa["score"]) for pa, pb in zip(a["per_image"], b["per_image"])]
        row["score_abs_diff"] = {"max": max(diffs), "mean": statistics.fmean(diffs)}
        rows.append(row)

    summary: dict[str, Any] = {"n_pairs": len(rows), "n_runs": 2 * len(rows)}
    for m in METRICS:
        defined = [r for r in rows if r[m]["diff"] is not None]
        worst = max(defined, key=lambda r: abs(r[m]["diff"]), default=None)
        summary[m] = {
            "max_abs_diff": abs(worst[m]["diff"]) if worst else None,
            "at": {"k": worst["k"], "seed": worst["seed"]} if worst else None,
            "n_undefined": len(rows) - len(defined),
            "undefined_at": [{"k": r["k"], "seed": r["seed"]} for r in rows if r[m]["diff"] is None],
        }
    worst = max(rows, key=lambda r: r["score_abs_diff"]["max"])
    summary["score_abs_diff"] = {"max": worst["score_abs_diff"]["max"],
                                 "at": {"k": worst["k"], "seed": worst["seed"]}}
    a0 = pairs[0][0]
    return {
        "reference": reference, "candidate": candidate, "rows": rows, "summary": summary,
        "provenance": {"git_commit": a0["git_commit"], "sweep": a0["sweep"]["name"],
                       "sweep_sha256": sorted({p[i]["sweep"]["sweep_sha256"] for p in pairs for i in (0, 1)}),
                       "exploratory": exploratory},
        "criterion": None,
    }


def _utc(s: str) -> datetime:
    return datetime.fromisoformat(s)


def timing_summary(progress: Sequence[Mapping[str, Any]],
                   results: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Run times from the progress log, and feature-extraction times from the
    results of the runs that built a cache."""
    done = [e for e in progress if e["event"] == "run_done"]
    seconds = [float(e["seconds"]) for e in done]
    builders = {(r["sweep"]["variant"], r["k"], r["seed"]): r for r in results
                if (r.get("feature_cache") or {}).get("built_this_run")}
    plain = [float(e["seconds"]) for e in done if (e["variant"], e["k"], e["seed"]) not in builders]
    start = next(e for e in progress if e["event"] == "sweep_start")
    end = next((e for e in reversed(progress) if e["event"] == "sweep_end"), None)

    def stats(xs: Sequence[float]) -> dict[str, float] | None:
        return {"n": len(xs), "min": min(xs), "median": statistics.median(xs), "max": max(xs)} if xs else None

    return {
        "sweep_seconds": (_utc(end["utc"]) - _utc(start["utc"])).total_seconds() if end else None,
        "run_seconds_all": stats(seconds),
        "run_seconds_without_cache_build": stats(plain),
        "cache_builds": [{"variant": v, "k": k, "seed": s, "run_seconds": float(next(
            e["seconds"] for e in done if (e["variant"], e["k"], e["seed"]) == (v, k, s))),
            "feature_seconds": r["timing_s"]["features"]} for (v, k, s), r in sorted(builders.items())],
        "per_run": [{"variant": e["variant"], "k": e["k"], "seed": e["seed"], "seconds": float(e["seconds"])}
                    for e in done],
    }


def staging_summary(staging: Mapping[str, Any]) -> dict[str, Any]:
    """What the data-staging record says, without its paths (they name the
    Kaggle account and dataset). A ``redaction`` note in the record (see the
    committed precision-check record) is passed through, so the report says
    that the record was redacted and how."""
    return {"source": staging.get("source"), "ok": staging.get("ok"),
            "started_utc": staging.get("started_utc"), "finished_utc": staging.get("finished_utc"),
            "seconds": (_utc(staging["finished_utc"]) - _utc(staging["started_utc"])).total_seconds()
            if staging.get("finished_utc") and staging.get("started_utc") else None,
            "archive_check_ok": (staging.get("archive_check") or {}).get("ok"),
            "n_archives_found": len((staging.get("found") or {}).get("archives", [])),
            "n_trees_found": len((staging.get("found") or {}).get("trees", [])),
            "integrity_ok": (staging.get("integrity") or {}).get("ok"),
            "integrity_inspected_images": staging.get("integrity_inspected_images"),
            "footprint": staging.get("footprint"),
            "disk": {k: (staging.get("disk") or {}).get(k) for k in ("checked_at", "free_bytes", "required_bytes")},
            "redaction": staging.get("redaction")}
