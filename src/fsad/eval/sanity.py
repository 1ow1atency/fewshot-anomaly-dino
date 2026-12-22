"""Compare sanity-check results with a pre-registered criterion.

The criterion lives in ``docs/sanity_check.md``, in a YAML block between
``<!-- sanity-criterion:begin -->`` and ``<!-- sanity-criterion:end -->``. This
module reads it from there; it holds no reference value or tolerance of its own.

The block defines **stages**. Each stage names its sweep, the setting every
results file must match, the grid, and reference values per metric. A reference
can be at two levels:

- ``mean_over_categories``: per k, our mean over runs of the per-run mean over
  the stage's categories;
- ``per_category``: per category and k, our mean over runs.

Rule, as the block parameterises it: a compared value passes if it lies within
``max(std_multiplier * ref_std, floor_points)`` of the reference mean, on
either side. Every metric is compared in percent. A metric or level without a
reference is reported with the status ``NO REFERENCE`` and does not enter the
verdict. A stage **passes** only if every referenced value passes and the grid
is complete, with every referenced metric defined. Anything missing makes it
INCOMPLETE, never PASS.

A stage may require an earlier one (``requires_pass``). :func:`check_passed_report`
checks the earlier stage's machine-readable verdict, and that the code is the
code that passed (:func:`fsad.utils.provenance.code_fingerprint`).

Aggregation goes through :mod:`fsad.eval.aggregate`, so the provenance rule
(ADR-012), the purpose rule and the ``nan`` rule all apply.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml

from fsad.eval.aggregate import (
    aggregate_results,
    check_provenance,
    check_purposes,
    summarise,
    summarise_results,
)
from fsad.utils.provenance import ProvenanceError, code_fingerprint, repo_root, sha256_file

__all__ = [
    "Comparison",
    "Criterion",
    "CriterionError",
    "GateError",
    "REPORT_VERSION",
    "SanityInputError",
    "Stage",
    "check_passed_report",
    "compare",
    "criterion_at_commit",
    "load_criterion",
    "parse_criterion",
    "read_results",
    "render_report",
    "verdict_record",
]

CRITERION_VERSION = 2
REPORT_VERSION = 1
_BLOCK = re.compile(
    r"<!-- sanity-criterion:begin -->\s*```yaml\n(.*?)```\s*<!-- sanity-criterion:end -->", re.S)
_TOP_KEYS = {"criterion_version", "status", "approved_by", "approved_on", "metrics", "tolerance", "stages"}
_STAGE_KEYS = {"sweep", "requires_pass", "setting", "grid", "reference"}
_SETTING_KEYS = {"purpose", "dataset", "backbone", "resolution", "support_strategy", "rotation", "masking"}
_KNOWN_METRICS = {"image_auroc", "pixel_auroc", "aupro"}
METRIC_LABELS = {"image_auroc": "Image AUROC", "pixel_auroc": "Pixel AUROC", "aupro": "AU-PRO (FPR ≤ 0.3)"}


class CriterionError(ValueError):
    """The criterion block is missing or malformed."""


class SanityInputError(ValueError):
    """The results do not belong to the setting the criterion describes."""


class GateError(RuntimeError):
    """A stage's prerequisite has not been met."""


Ref = tuple[float, float]


@dataclass(frozen=True)
class Stage:
    name: str
    sweep: str
    requires_pass: str | None
    setting: dict[str, Any]
    categories: tuple[str, ...]
    k: tuple[int, ...]
    runs: tuple[int, ...]
    source: str
    mean_ref: dict[tuple[str, int], Ref]               # (metric, k)
    category_ref: dict[tuple[str, str, int], Ref]      # (metric, category, k)

    @property
    def n_expected(self) -> int:
        return len(self.categories) * len(self.k) * len(self.runs)

    def referenced_metrics(self) -> set[str]:
        return {m for m, _ in self.mean_ref} | {m for m, _, _ in self.category_ref}


@dataclass(frozen=True)
class Criterion:
    raw: dict[str, Any]
    status: str
    metrics: tuple[str, ...]
    std_multiplier: float
    floor_points: float
    stages: dict[str, Stage]

    def tolerance(self, ref_std: float) -> float:
        return max(self.std_multiplier * ref_std, self.floor_points)

    def stage_for_sweep(self, sweep_name: str) -> Stage:
        found = [s for s in self.stages.values() if s.sweep == sweep_name]
        if not found:
            raise CriterionError(f"no stage of the criterion is for sweep {sweep_name!r}; stages: "
                                 + ", ".join(f"{s.name} ({s.sweep})" for s in self.stages.values()))
        return found[0]


def _ref(where: str, v: Any) -> Ref:
    if not isinstance(v, Mapping) or set(v) != {"mean", "std"}:
        raise CriterionError(f"{where} must be {{mean, std}}, got {v!r}")
    mean, std = v["mean"], v["std"]
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (mean, std)) or std < 0:
        raise CriterionError(f"{where} has invalid numbers: {v!r}")
    return float(mean), float(std)


def _keys(where: str, got: Any, expected: set[str]) -> None:
    if not isinstance(got, Mapping) or set(got) != expected:
        have = sorted(got) if isinstance(got, Mapping) else got
        raise CriterionError(f"{where} must have exactly the keys {sorted(expected)}, got {have}")


def _parse_stage(name: str, raw: Mapping[str, Any], metrics: Sequence[str]) -> Stage:
    _keys(f"stage {name}", raw, _STAGE_KEYS)
    setting = dict(raw["setting"])
    _keys(f"stage {name} setting", setting, _SETTING_KEYS)
    grid = raw["grid"]
    _keys(f"stage {name} grid", grid, {"categories", "k", "runs"})
    cats = tuple(grid["categories"])
    ks = tuple(int(k) for k in grid["k"])
    runs = tuple(int(r) for r in grid["runs"])
    if len(set(cats)) != len(cats) or len(set(ks)) != len(ks) or len(set(runs)) != len(runs) \
            or not cats or not ks or not runs:
        raise CriterionError(f"stage {name}: grid lists must be non-empty and distinct")
    ref = raw["reference"]
    _keys(f"stage {name} reference", ref, {"source", "mean_over_categories", "per_category"})
    mean_ref: dict[tuple[str, int], Ref] = {}
    for metric, by_k in (ref["mean_over_categories"] or {}).items():
        if metric not in metrics:
            raise CriterionError(f"stage {name}: metric {metric!r} is not in the criterion's metrics")
        got = {int(k) for k in by_k}
        if got != set(ks):
            raise CriterionError(f"stage {name}: {metric} reference k {sorted(got)} differ from grid k {sorted(ks)}")
        for k, v in by_k.items():
            mean_ref[(metric, int(k))] = _ref(f"stage {name} {metric} k={k}", v)
    category_ref: dict[tuple[str, str, int], Ref] = {}
    for metric, by_cat in (ref["per_category"] or {}).items():
        if metric not in metrics:
            raise CriterionError(f"stage {name}: metric {metric!r} is not in the criterion's metrics")
        if set(by_cat) != set(cats):
            raise CriterionError(f"stage {name}: {metric} per-category reference covers "
                                 f"{sorted(by_cat)}, not the grid's categories {sorted(cats)}")
        for cat, by_k in by_cat.items():
            got = {int(k) for k in by_k}
            if got != set(ks):
                raise CriterionError(f"stage {name}: {metric} {cat} reference k {sorted(got)} "
                                     f"differ from grid k {sorted(ks)}")
            for k, v in by_k.items():
                category_ref[(metric, cat, int(k))] = _ref(f"stage {name} {metric} {cat} k={k}", v)
    if not mean_ref and not category_ref:
        raise CriterionError(f"stage {name} has no reference value at all")
    if not isinstance(raw["sweep"], str) or not raw["sweep"]:
        raise CriterionError(f"stage {name}: sweep must be a sweep name")
    return Stage(name=name, sweep=raw["sweep"], requires_pass=raw["requires_pass"], setting=setting,
                 categories=cats, k=ks, runs=runs, source=" ".join(str(ref["source"]).split()),
                 mean_ref=mean_ref, category_ref=category_ref)


def parse_criterion(text: str) -> Criterion:
    """Parse the criterion block out of the markdown ``text``."""
    blocks = _BLOCK.findall(text)
    if len(blocks) != 1:
        raise CriterionError(f"expected exactly one sanity-criterion block, found {len(blocks)}")
    raw = yaml.safe_load(blocks[0])
    try:
        _keys("criterion block", raw, _TOP_KEYS)
        if raw["criterion_version"] != CRITERION_VERSION:
            raise CriterionError(f"unsupported criterion_version {raw['criterion_version']!r}")
        if raw["status"] not in ("Proposed", "Approved"):
            raise CriterionError(f"status must be Proposed or Approved, got {raw['status']!r}")
        if raw["status"] == "Approved" and not (raw.get("approved_by") and raw.get("approved_on")):
            raise CriterionError("an Approved criterion needs approved_by and approved_on")
        metrics = tuple(raw["metrics"])
        if not metrics or not set(metrics) <= _KNOWN_METRICS or len(set(metrics)) != len(metrics):
            raise CriterionError(f"metrics must be distinct names from {sorted(_KNOWN_METRICS)}")
        tol = raw["tolerance"]
        _keys("tolerance", tol, {"std_multiplier", "floor_points"})
        stages_raw = raw["stages"]
        if not isinstance(stages_raw, Mapping) or not stages_raw:
            raise CriterionError("stages must be a non-empty mapping")
        stages = {name: _parse_stage(name, s, metrics) for name, s in stages_raw.items()}
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        if isinstance(exc, CriterionError):
            raise
        raise CriterionError(f"malformed criterion block: {exc!r}") from exc
    sweeps = [s.sweep for s in stages.values()]
    if len(set(sweeps)) != len(sweeps):
        raise CriterionError("two stages name the same sweep")
    for s in stages.values():
        if s.requires_pass is not None and (s.requires_pass not in stages or s.requires_pass == s.name):
            raise CriterionError(f"stage {s.name} requires unknown stage {s.requires_pass!r}")
    return Criterion(raw=raw, status=raw["status"], metrics=metrics,
                     std_multiplier=float(tol["std_multiplier"]), floor_points=float(tol["floor_points"]),
                     stages=stages)


def load_criterion(path: Path) -> Criterion:
    return parse_criterion(Path(path).read_text())


def criterion_at_commit(commit: str, rel_path: str) -> tuple[str, Criterion | None]:
    """The criterion as committed at ``commit``: ``("ok", criterion)``, or a
    reason (``"absent"``, ``"unreadable"``) and ``None``."""
    try:
        out = subprocess.run(["git", "show", f"{commit}:{rel_path}"], cwd=repo_root(),
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "unreadable", None
    if out.returncode != 0:
        return "absent", None
    try:
        return "ok", parse_criterion(out.stdout)
    except CriterionError:
        return "unreadable", None


def read_results(results_dir: Path) -> list[dict[str, Any]]:
    """Every results JSON under ``results_dir`` (a sweep's ``results/``)."""
    return [json.loads(p.read_text()) for p in sorted(Path(results_dir).rglob("*.json"))]


def _setting_of(r: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "purpose": r.get("purpose"), "dataset": r.get("dataset"),
        "backbone": (r.get("backbone") or {}).get("name"),
        "resolution": r["config"]["features"]["preprocess"]["size"],
        "support_strategy": r.get("strategy"),
        "rotation": r["settings"]["rotation"]["policy"],
        "masking": r["settings"]["masking"]["policy"],
    }


def _record(r: Mapping[str, Any], metric: str) -> dict[str, Any]:
    value = r["metrics"].get(metric)
    return {metric: float("nan") if value is None else 100.0 * value, "git_commit": r["git_commit"],
            "git_dirty": r["git_dirty"], "exploratory": r["exploratory"], "purpose": r["purpose"]}


@dataclass
class Comparison:
    criterion: Criterion
    stage: Stage
    outcome: str                                   # PASS | FAIL | INCOMPLETE
    per_k: list[dict[str, Any]] = field(default_factory=list)          # one row per (metric, k)
    per_category: list[dict[str, Any]] = field(default_factory=list)   # one per (metric, category, k)
    missing: list[tuple[str, int, int]] = field(default_factory=list)
    undefined: dict[str, list[tuple[str, int, int]]] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, list[str]] = field(default_factory=dict)
    n_results: int = 0

    def failures(self) -> list[str]:
        out = [f"{r['metric']} k={r['k']} mean" for r in self.per_k if r["verdict"] == "FAIL"]
        out += [f"{r['metric']} {r['category']} k={r['k']}" for r in self.per_category if r["verdict"] == "FAIL"]
        return out


def _verdict(mean: float, ref: Ref, tol: float) -> str:
    return "PASS" if abs(mean - ref[0]) <= tol + 1e-9 else "FAIL"


def compare(results: Sequence[Mapping[str, Any]], criterion: Criterion, stage: Stage | str, *,
            exploratory: bool = False) -> Comparison:
    """Check the results against one stage's setting and rule."""
    c = criterion
    st = c.stages[stage] if isinstance(stage, str) else stage
    if not results:
        raise SanityInputError("no results to compare")
    grid = {(cat, k, s) for cat in st.categories for k in st.k for s in st.runs}
    by_cell: dict[tuple[str, int, int], Mapping[str, Any]] = {}
    for r in results:
        if r.get("purpose") != "sanity_check":
            raise SanityInputError(f"{r.get('category')} k={r.get('k')} seed={r.get('seed')}: "
                                   f"purpose {r.get('purpose')!r}; only sanity_check results are compared")
        got = _setting_of(r)
        if got != st.setting:
            diff = {k: (got[k], st.setting[k]) for k in got if got[k] != st.setting[k]}
            raise SanityInputError(f"{r['category']} k={r['k']} seed={r['seed']}: setting differs "
                                   f"from stage {st.name} (got, expected): {diff}")
        cell = (r["category"], int(r["k"]), int(r["seed"]))
        if cell not in grid:
            raise SanityInputError(f"result {cell} is outside stage {st.name}'s grid")
        if cell in by_cell:
            raise SanityInputError(f"two results for {cell}")
        by_cell[cell] = r
    expected = [(cat, k, s) for k in st.k for s in st.runs for cat in st.categories]
    missing = [cell for cell in expected if cell not in by_cell]
    undefined = {m: sorted(cell for cell, r in by_cell.items() if r["metrics"].get(m) is None)
                 for m in c.metrics}

    # Provenance (ADR-012) and purpose rules over every record, before any number.
    all_records = [_record(r, c.metrics[0]) for r in by_cell.values()]
    head = check_provenance(all_records, exploratory=exploratory, name="sanity results")
    if check_purposes(all_records, name="sanity results")["purpose"] != "sanity_check":
        raise SanityInputError("only sanity_check results are compared")

    per_k, per_category = [], []
    for m in c.metrics:
        for k in st.k:
            row: dict[str, Any] = {"metric": m, "k": k}
            run_means = []
            for s in st.runs:
                recs = [_record(by_cell[(cat, k, s)], m) for cat in st.categories if (cat, k, s) in by_cell]
                if len(recs) != len(st.categories) or any(rec[m] != rec[m] for rec in recs):
                    run_means = None
                    break
                run_means.append(aggregate_results(recs, m, "mean", exploratory=exploratory)["value"])
            if run_means is None:
                row.update(mean=None, std=None, n_runs=0)
            else:
                sm = summarise(run_means, name=f"{m} k={k} run means")
                row.update(mean=sm.mean, std=sm.std, n_runs=sm.n_used, run_means=run_means)
            ref = st.mean_ref.get((m, k))
            if ref is None:
                row["verdict"] = "NO REFERENCE"
            else:
                tol = c.tolerance(ref[1])
                row.update(ref_mean=ref[0], ref_std=ref[1], tolerance=tol)
                if row["mean"] is None:
                    row["verdict"] = "INCOMPLETE"
                else:
                    row.update(diff=row["mean"] - ref[0], verdict=_verdict(row["mean"], ref, tol))
            per_k.append(row)

        for cat in st.categories:
            for k in st.k:
                recs = [_record(by_cell[(cat, k, s)], m) for s in st.runs if (cat, k, s) in by_cell]
                row = {"metric": m, "category": cat, "k": k, "n_runs": len(recs)}
                complete = len(recs) == len(st.runs) and all(rec[m] == rec[m] for rec in recs)
                if complete:
                    sm = summarise_results(recs, m, exploratory=exploratory)
                    row.update(mean=sm["mean"], std=sm["std"])
                else:
                    row.update(mean=None, std=None)
                ref = st.category_ref.get((m, cat, k))
                if ref is None:
                    row["verdict"] = "NO REFERENCE"
                else:
                    tol = c.tolerance(ref[1])
                    row.update(ref_mean=ref[0], ref_std=ref[1], tolerance=tol)
                    if not complete:
                        row["verdict"] = "INCOMPLETE"
                    else:
                        row.update(diff=row["mean"] - ref[0], verdict=_verdict(row["mean"], ref, tol))
                per_category.append(row)

    judged = [r["verdict"] for r in per_k + per_category if r["verdict"] != "NO REFERENCE"]
    referenced_undefined = any(undefined[m] for m in st.referenced_metrics())
    if missing or referenced_undefined or "INCOMPLETE" in judged:
        outcome = "INCOMPLETE"
    else:
        outcome = "PASS" if all(v == "PASS" for v in judged) else "FAIL"
    env = {
        "gpu": sorted({str(r["environment"].get("gpu")) for r in by_cell.values()}),
        "torch": sorted({str(r["environment"].get("torch")) for r in by_cell.values()}),
        "device": sorted({str(r["environment"].get("device")) for r in by_cell.values()}),
    }
    prov = {"exploratory": head["exploratory"], "git_commits": head["git_commits"],
            "n_exploratory_inputs": head["n_exploratory_inputs"]}
    return Comparison(c, st, outcome, per_k, per_category, missing, undefined, prov, env, len(by_cell))


# --------------------------------------------------------------------- verdict file and gate

def verdict_record(cmp: Comparison, *, criterion_path: Path,
                   fingerprint: Callable[[str], dict[str, str | None]] = code_fingerprint,
                   ) -> dict[str, Any]:
    """The machine-readable verdict written beside the markdown report.

    ``code_fingerprint`` is taken at the results' commit, so a later stage can
    check it runs the code that produced this verdict.
    """
    commits = cmp.provenance["git_commits"]
    try:
        fp = fingerprint(commits[0]) if len(commits) == 1 else None
    except ProvenanceError:
        fp = None
    return {
        "report_version": REPORT_VERSION, "stage": cmp.stage.name, "sweep": cmp.stage.sweep,
        "outcome": cmp.outcome, "exploratory": cmp.provenance["exploratory"],
        "criterion_status": cmp.criterion.status, "criterion_sha256": sha256_file(Path(criterion_path)),
        "results_commits": commits, "code_fingerprint": fp, "n_results": cmp.n_results,
        "n_expected": cmp.stage.n_expected, "failures": cmp.failures(),
    }


def check_passed_report(
    path: Path, *, stage: str | None = None,
    fingerprint: Mapping[str, str | None] | Callable[[], Mapping[str, str | None]] | None = None,
) -> dict[str, Any]:
    """Raise :class:`GateError` unless ``path`` is a PASS verdict that can gate
    the next stage: approved criterion, not exploratory, one results commit,
    (if given) the expected stage, and a code fingerprint equal to
    ``fingerprint`` (default: this checkout's ``HEAD``). A callable
    ``fingerprint`` is only called once everything else has been checked."""
    path = Path(path)
    if not path.is_file():
        raise GateError(f"{path} does not exist: the required stage has no committed verdict")
    try:
        v = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise GateError(f"{path} is not valid JSON: {exc}") from exc
    problems = []
    if v.get("report_version") != REPORT_VERSION:
        problems.append(f"report_version {v.get('report_version')!r}")
    if stage is not None and v.get("stage") != stage:
        problems.append(f"it is the verdict of stage {v.get('stage')!r}, not {stage!r}")
    if v.get("outcome") != "PASS":
        problems.append(f"outcome is {v.get('outcome')!r}, not PASS")
    if v.get("exploratory") is not False:
        problems.append("it is exploratory")
    if v.get("criterion_status") != "Approved":
        problems.append(f"criterion status was {v.get('criterion_status')!r}")
    if len(v.get("results_commits") or []) != 1 or not v.get("code_fingerprint"):
        problems.append("it does not name exactly one results commit with a code fingerprint")
    if not problems:
        try:
            if fingerprint is None:
                here = code_fingerprint("HEAD")
            elif callable(fingerprint):
                here = fingerprint()
            else:
                here = fingerprint
        except ProvenanceError as exc:
            raise GateError(f"cannot fingerprint the code to compare: {exc}") from exc
        changed = sorted(p for p in set(here) | set(v["code_fingerprint"])
                         if here.get(p) != v["code_fingerprint"].get(p))
        if changed:
            problems.append(f"the code differs from the code that passed ({', '.join(changed)} changed "
                            f"since {v['results_commits'][0][:12]}); re-run the required stage first")
    if problems:
        raise GateError(f"{path} does not allow this stage: " + "; ".join(problems))
    return v


# --------------------------------------------------------------------- report

def _f(x: float | None, nd: int = 2) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _ref_text(row: Mapping[str, Any]) -> str:
    return f"{row['ref_mean']:.1f} ± {row['ref_std']:.1f}" if "ref_mean" in row else "—"


def render_report(cmp: Comparison, *, criterion_path: Path, results_dir: Path,
                  report_provenance: Mapping[str, Any],
                  at_commit: Callable[[str, str], tuple[str, Criterion | None]] = criterion_at_commit,
                  gate: str | None = None,
                  ) -> str:
    """The markdown report. States only what the numbers show.

    ``gate`` is a sentence on the required stage's verdict, if the stage has one.
    """
    c, st = cmp.criterion, cmp.stage
    try:
        rel = str(Path(criterion_path).resolve().relative_to(repo_root()))
    except ValueError:
        rel = str(criterion_path)
    lines = [
        f"# Sanity check report: {st.name} ({st.sweep})",
        "",
        "SANITY CHECK. Not a result of the research plan. AnomalyDINO's values are "
        f"theirs ({st.source}).",
        "",
        f"**Outcome: {cmp.outcome}**" + ("" if c.status == "Approved"
                                         else f" (criterion status: {c.status}; not yet approved)"),
        "",
        "## Inputs",
        "",
        f"- Setting: {', '.join(f'{k} {v}' for k, v in st.setting.items())}.",
        f"- Results: `{results_dir}`, {cmp.n_results} files; expected {st.n_expected}.",
        f"- Results commits: {', '.join(cmp.provenance['git_commits'])}.",
        f"- Exploratory: {cmp.provenance['exploratory']} "
        f"({cmp.provenance['n_exploratory_inputs']} exploratory inputs).",
        f"- GPU: {', '.join(cmp.environment['gpu'])}; torch: {', '.join(cmp.environment['torch'])}.",
        f"- Criterion: `{rel}`, SHA-256 {sha256_file(Path(criterion_path))}, status {c.status}.",
    ]
    for commit in cmp.provenance["git_commits"]:
        status, then = at_commit(commit, rel)
        if then is None:
            lines.append(f"- Criterion at results commit {commit[:12]}: {status} "
                         "(the criterion used was not committed there).")
        else:
            same = "identical to" if then.raw == c.raw else "DIFFERENT from"
            lines.append(f"- Criterion at results commit {commit[:12]}: {same} the one used; "
                         f"status then: {then.status}.")
    if st.requires_pass:
        lines.append(f"- Required stage {st.requires_pass}: {gate or 'not checked'}")
    lines += ["", f"Rule: |ours − theirs| ≤ max({c.std_multiplier:g} × their std, "
                  f"{c.floor_points:g} points), two-sided, in %. Ours is the mean over runs "
                  f"{list(st.runs)}; at the mean level, of the per-run mean over "
                  f"{len(st.categories)} categories. NO REFERENCE values do not enter the outcome."]
    if cmp.missing:
        shown = ", ".join(f"{cat}/k{k}/run{s}" for cat, k, s in cmp.missing[:20])
        lines += ["", f"Missing results ({len(cmp.missing)}): {shown}"
                  + (" …" if len(cmp.missing) > 20 else "")]
    for m in c.metrics:
        if cmp.undefined.get(m):
            cells = cmp.undefined[m]
            lines += ["", f"Undefined {m} ({len(cells)}): "
                      + ", ".join(f"{cat}/k{k}/run{s}" for cat, k, s in cells[:20])
                      + (" …" if len(cells) > 20 else "")]
    for m in c.metrics:
        lines += ["", f"## {METRIC_LABELS[m]}", "",
                  f"### Mean over the {len(st.categories)} categories, per k", "",
                  "| k | ours mean | ours std | runs | theirs | difference | tolerance | verdict |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in (r for r in cmp.per_k if r["metric"] == m):
            lines.append(f"| {row['k']} | {_f(row['mean'])} | {_f(row['std'])} | {row['n_runs']} | "
                         f"{_ref_text(row)} | {_f(row.get('diff'))} | {_f(row.get('tolerance'))} | "
                         f"{row['verdict']} |")
        rows = [r for r in cmp.per_category if r["metric"] == m]
        lines += ["", "### Per category", ""]
        if any("ref_mean" in r for r in rows):
            lines += ["| category | k | ours mean ± std | theirs | difference | tolerance | verdict |",
                      "|---|---|---|---|---|---|---|"]
            for row in rows:
                ours = "—" if row["mean"] is None else f"{row['mean']:.2f} ± {row['std']:.2f}"
                lines.append(f"| {row['category']} | {row['k']} | {ours} | {_ref_text(row)} | "
                             f"{_f(row.get('diff'))} | {_f(row.get('tolerance'))} | {row['verdict']} |")
        else:
            lines += ["Our mean ± std over runs. NO REFERENCE: the criterion gives no "
                      "per-category value for this metric in this stage.", "",
                      "| category | " + " | ".join(f"k={k}" for k in st.k) + " |",
                      "|---|" + "---|" * len(st.k)]
            for cat in st.categories:
                cells = [("—" if r["mean"] is None else f"{r['mean']:.2f} ± {r['std']:.2f}")
                         for r in rows if r["category"] == cat]
                lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    failures = cmp.failures()
    if failures:
        lines += ["", "## Failed comparisons", "", *(f"- {f}" for f in failures)]
    lines += ["", "## Report provenance", "",
              f"- Written by `scripts/compare_sanity.py` at commit {report_provenance['git_commit']} "
              f"(dirty: {report_provenance['git_dirty']}, exploratory: {report_provenance['exploratory']}).",
              ""]
    return "\n".join(lines)
