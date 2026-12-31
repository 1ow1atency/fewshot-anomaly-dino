"""Run a sweep: validate every run, resume, share features, log progress.

Order of work, and what is written when:

1. ``run_provenance`` first (ADR-012): a dirty or unknown tree stops a
   non-exploratory sweep before anything else.
2. The sweep file is parsed. Each verdict in ``requires_passed`` must be a PASS for this code
   (:func:`fsad.eval.sanity.check_passed_report`), or the sweep stops, dry run
   included. The sanity check's stage B, which scores held-out test sets,
   waits for stage A this way (docs/sanity_check.md).
3. The sweep is expanded; **every** run is prepared
   (:func:`fsad.pipeline.prepare_run`), which applies the same rules as a
   single run: purpose, support strategy, masking, conventions. One invalid
   cell stops the sweep before the first run starts.
4. Existing results are classified, read-only. A results file counts as done
   only if it matches the run exactly: schema, purpose, dataset, category, k,
   seed, the hash of the run's generated config, this sweep and variant, and
   the current commit and exploratory label. Anything else stops the sweep with
   the list of offending files. Results are never overwritten, and results
   from another commit or another sweep definition are never mixed in.
5. The feature-cache size of the pending runs is estimated
   (:mod:`fsad.sweep.disk`) and compared with ``disk.max_cache_gb`` and with the
   free space. Either limit stops the sweep. ``dry_run`` stops here.
6. Only now is anything written: ``sweep.json`` (the sweep's identity, checked
   on every restart), the generated configs, and ``progress.jsonl``.
7. Runs execute category by category. Runs that share a feature key share one
   :class:`fsad.pipeline.FeatureContext`, and backbones are loaded once per
   sweep. With ``disk.clear_category_cache``, a category's cache directories
   are deleted once its last run has finished.

A run that raises (or an interrupt) is logged and stops the sweep. Its results
file is written atomically at the very end of the run, so an interrupted run
leaves no file and is simply run again on restart.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from fsad.eval.sanity import GateError, check_passed_report
from fsad.features.backbones import load_extractor
from fsad.pipeline import (
    RESULTS_SCHEMA_VERSION,
    FeatureContext,
    PreparedRun,
    execute_run,
    prepare_run,
)
from fsad.sweep.disk import GB, dir_bytes, disk_usage, estimate_cache
from fsad.sweep.spec import ExpandedRun, SweepSpec, expand, load_sweep
from fsad.utils.provenance import repo_root, run_provenance, utc_now_iso

__all__ = ["DiskBudgetError", "SweepError", "SweepGateError", "SweepOutcome", "SweepResumeError", "run_sweep"]


class SweepError(RuntimeError):
    """The sweep cannot start or continue."""


class SweepResumeError(SweepError):
    """Existing output does not belong to this sweep, commit or definition."""


class SweepGateError(SweepError):
    """A verdict the sweep requires (``requires_passed``) is not a PASS for this code."""


class DiskBudgetError(SweepError):
    """The estimated feature cache exceeds the configured limit or free space."""


@dataclass
class SweepOutcome:
    directory: Path
    n_runs: int
    n_skipped: int
    n_executed: int = 0
    results: list[Path] = field(default_factory=list)
    estimate: dict[str, Any] = field(default_factory=dict)
    dry_run: bool = False


def flushed_print(message: str) -> None:
    """The default ``echo``: printed and flushed at once. Under a notebook the
    sweep's stdout is a pipe, which Python buffers in 8 KB blocks; without the
    flush a whole sweep's progress lines can stay hidden until it ends."""
    print(message, flush=True)


class ProgressLog:
    """Append-only JSON lines, one event per line, flushed as written."""

    def __init__(self, path: Path, echo: Callable[[str], None]) -> None:
        self.path = path
        self.echo = echo
        path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, kind: str, /, **fields: Any) -> None:
        record = {"utc": utc_now_iso(), "event": kind, **fields}
        with open(self.path, "a") as fh:
            fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        detail = " ".join(f"{k}={v}" for k, v in fields.items() if not isinstance(v, (dict, list)))
        self.echo(f"[sweep] {kind} {detail}".rstrip())


def _display(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(repo_root()))
    except ValueError:
        return str(path)


def _check_existing(path: Path, run: ExpandedRun, prepared: PreparedRun, spec: SweepSpec,
                    provenance: dict[str, Any]) -> str | None:
    """``None`` if the results file is a complete result of exactly this run."""
    try:
        r = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return f"unreadable ({type(exc).__name__})"
    expected = {
        "schema_version": RESULTS_SCHEMA_VERSION, "purpose": spec.purpose,
        "dataset": prepared.dataset, "category": run.category, "k": run.k, "seed": run.seed,
        "config_sha256": run.config_sha256, "git_commit": provenance["git_commit"],
        "exploratory": provenance["exploratory"],
    }
    for key, value in expected.items():
        if r.get(key) != value:
            return f"{key} is {r.get(key)!r}, expected {value!r}"
    sweep = r.get("sweep") or {}
    if sweep.get("name") != spec.name or sweep.get("variant") != run.variant:
        return f"belongs to sweep {sweep.get('name')!r} variant {sweep.get('variant')!r}"
    if not isinstance(r.get("metrics"), dict) or "image_auroc" not in r["metrics"]:
        return "has no metrics"
    return None


def _state(spec: SweepSpec, provenance: dict[str, Any], n_runs: int) -> dict[str, Any]:
    return {"name": spec.name, "sweep_file": _display(spec.path), "sweep_sha256": spec.sha256,
            "purpose": spec.purpose, "git_commit": provenance["git_commit"],
            "exploratory": provenance["exploratory"], "n_runs": n_runs}


def _check_state(path: Path, state: dict[str, Any]) -> None:
    if not path.exists():
        return
    old = json.loads(path.read_text())
    for key in ("sweep_sha256", "git_commit", "exploratory", "n_runs"):
        if old.get(key) != state[key]:
            raise SweepResumeError(
                f"{path} records {key} = {old.get(key)!r}, but this sweep has "
                f"{state[key]!r}. A sweep directory holds one sweep definition run "
                "at one commit. Results are never overwritten or mixed: give the "
                "sweep a new name, or move the old directory away after checking it."
            )


def run_sweep(
    sweep_path: Path | str,
    *,
    exploratory: bool = False,
    dry_run: bool = False,
    echo: Callable[[str], None] = flushed_print,
) -> SweepOutcome:
    """Run (or resume) the sweep and return what was done."""
    provenance = run_provenance(exploratory=exploratory)       # first: ADR-012
    spec = load_sweep(sweep_path)
    for gate in spec.requires_passed:                          # before anything reads data
        try:
            check_passed_report(gate)
        except GateError as exc:
            raise SweepGateError(f"sweep {spec.name} may not run: {exc}") from exc
        echo(f"[sweep] gate OK: {_display(gate)} is a PASS for this code")
    directory = spec.directory_for(exploratory)
    runs = expand(spec, exploratory=exploratory)

    # 2. Validate every cell before anything runs or is written.
    prepared = [prepare_run(r.cfg, r.config_path, exploratory=exploratory,
                            results_root=directory / "results", results_label=r.variant)
                for r in runs]
    for p in prepared:
        if p.purpose != spec.purpose:
            raise SweepError(f"{p.config_path}: purpose {p.purpose!r} differs from the sweep's")
    known = set(prepared[0].reader.categories)
    unknown = [c for c in spec.categories if c not in known]
    if unknown:
        raise SweepError(f"categories not in {prepared[0].dataset}: {unknown}")
    if len({p.results_path for p in prepared}) != len(prepared):
        raise SweepError("two runs of the grid would write the same results file")

    # 3. Resume: classify existing results, read-only.
    state = _state(spec, provenance, len(runs))
    _check_state(directory / "sweep.json", state)
    done, bad = set(), []
    for i, (r, p) in enumerate(zip(runs, prepared)):
        if p.results_path.exists():
            reason = _check_existing(p.results_path, r, p, spec, provenance)
            if reason is None:
                done.add(i)
            else:
                bad.append(f"{_display(p.results_path)}: {reason}")
        if r.config_path.exists() and r.config_path.read_text() != r.config_text:
            bad.append(f"{_display(r.config_path)}: differs from what this sweep generates")
    if bad:
        raise SweepResumeError(
            f"{len(bad)} existing file(s) do not belong to this run of the sweep; nothing "
            "was overwritten:\n  " + "\n  ".join(bad[:10])
        )
    pending = [i for i in range(len(runs)) if i not in done]

    # 4. Disk budget for what is left.
    groups: dict[Any, list[PreparedRun]] = {}
    for i in pending:
        groups.setdefault(prepared[i].feature_key, []).append(prepared[i])
    estimate = estimate_cache(groups.values())
    peak = estimate.peak_bytes(clear_category_cache=spec.clear_category_cache)
    cache_roots = sorted({str(p.cache_root) for p in prepared})
    usage = {root: disk_usage(Path(root)) for root in cache_roots}
    outcome = SweepOutcome(directory, len(runs), len(done), dry_run=dry_run,
                           estimate={**estimate.as_dict(), "peak_gb": round(peak / GB, 3),
                                     "clear_category_cache": spec.clear_category_cache,
                                     "max_cache_gb": spec.max_cache_gb, "disk": usage})
    if peak > spec.max_cache_gb * GB:
        raise DiskBudgetError(
            f"estimated feature cache {peak / GB:.2f} GB exceeds disk.max_cache_gb "
            f"{spec.max_cache_gb} ({'per category' if spec.clear_category_cache else 'in total'}; "
            f"per category: {estimate.as_dict()['per_category_gb']})"
        )
    for root, u in usage.items():
        if peak > u["free_gb"] * GB:
            raise DiskBudgetError(f"estimated feature cache {peak / GB:.2f} GB exceeds the "
                                  f"{u['free_gb']} GB free under {root}")
    if dry_run:
        echo(f"[sweep] dry run: {len(runs)} runs, {len(done)} done, {len(pending)} pending; "
             f"estimated peak cache {peak / GB:.2f} GB")
        return outcome

    # 5. Write the sweep's identity, its configs and the log.
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "sweep.json"
    if not state_path.exists():
        state_path.write_text(json.dumps({**state, "created_utc": utc_now_iso()},
                                         indent=2, sort_keys=True) + "\n")
    for r in runs:
        if not r.config_path.exists():
            r.config_path.parent.mkdir(parents=True, exist_ok=True)
            r.config_path.write_text(r.config_text)
    log = ProgressLog(directory / "progress.jsonl", echo)
    log.event("sweep_start", name=spec.name, git_commit=provenance["git_commit"],
              exploratory=provenance["exploratory"], n_runs=len(runs), n_done=len(done),
              n_pending=len(pending), estimate=outcome.estimate)
    tracker = None
    if spec.mlflow_enabled:
        from fsad.sweep.tracking import MlflowTracker
        tracker = MlflowTracker(spec.mlflow_dir, spec.name)

    # 6. Execute, category by category.
    extractors: dict[Any, Any] = {}

    def extractor_for(p: PreparedRun) -> Callable[[], Any]:
        def get() -> Any:
            if p.extractor_key not in extractors:
                extractors[p.extractor_key] = load_extractor(
                    p.backbone, pretrained=p.pretrained, options=p.backbone_options).to(p.device)
            return extractors[p.extractor_key]
        return get

    sweep_info = {"name": spec.name, "sweep_file": _display(spec.path), "sweep_sha256": spec.sha256}
    for category in spec.categories:
        todo = [i for i in pending if runs[i].category == category]
        contexts: dict[Any, FeatureContext] = {}
        for i in todo:
            r, p = runs[i], prepared[i]
            now = run_provenance(exploratory=exploratory)
            if now["git_commit"] != provenance["git_commit"]:
                raise SweepError(f"HEAD moved from {provenance['git_commit']} to "
                                 f"{now['git_commit']} during the sweep")
            ctx = contexts.get(p.feature_key)
            if ctx is None:
                ctx = contexts[p.feature_key] = FeatureContext(p, provenance, extractor_for(p))
            fields = {"variant": r.variant, "category": category, "k": r.k, "seed": r.seed}
            log.event("run_start", **fields)
            t0 = time.perf_counter()
            try:
                path = execute_run(p, ctx, provenance, sweep={**sweep_info, "variant": r.variant})
            except BaseException as exc:
                log.event("run_interrupted" if isinstance(exc, KeyboardInterrupt) else "run_failed",
                          **fields, error=f"{type(exc).__name__}: {exc}")
                raise
            payload = json.loads(path.read_text())
            outcome.n_executed += 1
            outcome.results.append(path)
            log.event("run_done", **fields, seconds=round(time.perf_counter() - t0, 3),
                      image_auroc=payload["metrics"]["image_auroc"], results=_display(path))
            if tracker is not None:
                tracker.log_run(f"{r.variant}/{category}/k{r.k}/seed{r.seed}", path, payload)
        if contexts:
            dirs = sorted({d for c in contexts.values() for d in c.directories})
            sizes = {_display(d): round(dir_bytes(d) / GB, 3) for d in dirs}
            contexts.clear()
            if spec.clear_category_cache:
                for d in dirs:
                    roots = [Path(root).resolve() for root in cache_roots]
                    if not any(Path(d).resolve().is_relative_to(root) for root in roots):
                        raise SweepError(f"refusing to delete {d}: not under a cache root")
                    shutil.rmtree(d)
            log.event("category_done", category=category, cache_gb=sizes,
                      cache_cleared=spec.clear_category_cache,
                      disk={root: disk_usage(Path(root)) for root in cache_roots})
    log.event("sweep_end", n_runs=len(runs), n_skipped=len(done), n_executed=outcome.n_executed)
    return outcome
