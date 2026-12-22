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

**Explained deviations.** A FAIL triggers investigation, never tuning. The
criterion registers the deviations from AnomalyDINO (ADR-014) that may explain
a FAIL, each with the config override that switches it to AnomalyDINO's
behaviour. A failing value becomes ``EXPLAINED DEVIATION`` only if a controlled
experiment explains it. That experiment must:

- run on DEV only;
- use the same code as the stage;
- use the same supports;
- differ from the stage's config by exactly one registered override;
- bring the value within tolerance on its own.

If every non-passing value is explained this way, the stage outcome is
``PASS WITH EXPLAINED DEVIATIONS``, which unlocks the next stage like a PASS.
Any other failing value stays FAIL.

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
    "PASSING_OUTCOMES",
    "Comparison",
    "Deviation",
    "Explanation",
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
    "load_explanations",
    "parse_explanations",
    "parse_criterion",
    "read_results",
    "render_report",
    "verdict_record",
]

CRITERION_VERSION = 2
REPORT_VERSION = 1
_BLOCK = re.compile(
    r"<!-- sanity-criterion:begin -->\s*```yaml\n(.*?)```\s*<!-- sanity-criterion:end -->", re.S)
_TOP_KEYS = {"criterion_version", "status", "approved_by", "approved_on", "metrics", "tolerance", "stages",
             "explained_deviations"}
EXPLAINED = "EXPLAINED DEVIATION"
PASS_EXPLAINED = "PASS WITH EXPLAINED DEVIATIONS"
#: Outcomes that unlock a stage that requires this one.
PASSING_OUTCOMES = ("PASS", PASS_EXPLAINED)
#: Where controlled experiments may run. Only the MVTec AD DEV split exists.
_EXPERIMENT_SCOPES = ("mvtec_dev",)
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
class Deviation:
    """A documented deviation from AnomalyDINO and the override that switches it off."""

    id: str
    adr: str
    override: dict[str, Any]          # dotted config path -> AnomalyDINO's value


@dataclass(frozen=True)
class Criterion:
    raw: dict[str, Any]
    status: str
    metrics: tuple[str, ...]
    std_multiplier: float
    floor_points: float
    stages: dict[str, Stage]
    deviations: dict[str, Deviation] = field(default_factory=dict)
    experiment_scope: str = "mvtec_dev"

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
        ed = raw["explained_deviations"]
        _keys("explained_deviations", ed, {"experiment_scope", "deviations"})
        if ed["experiment_scope"] not in _EXPERIMENT_SCOPES:
            raise CriterionError(f"experiment_scope must be one of {_EXPERIMENT_SCOPES}")
        deviations = {}
        for dev_id, d in (ed["deviations"] or {}).items():
            _keys(f"deviation {dev_id}", d, {"adr", "override"})
            if not isinstance(d["override"], Mapping) or not d["override"] or not str(d["adr"]).strip():
                raise CriterionError(f"deviation {dev_id} needs an adr reference and a non-empty override")
            deviations[dev_id] = Deviation(dev_id, " ".join(str(d["adr"]).split()), dict(d["override"]))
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
                     stages=stages, deviations=deviations, experiment_scope=ed["experiment_scope"])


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


@dataclass(frozen=True)
class Explanation:
    """One claim that a FAIL is explained by one registered deviation."""

    metric: str
    category: str | None              # None: the mean-over-categories value
    k: int
    deviation: str
    experiment_sweep: str             # the controlled experiment's sweep file
    investigation: str                # what was looked at, in words

    @property
    def label(self) -> str:
        return f"{self.metric} {self.category or 'mean'} k={self.k}"


_EXPLANATION_KEYS = {"metric", "category", "k", "deviation", "experiment_sweep", "investigation"}


def parse_explanations(text: str, criterion: Criterion, stage: Stage) -> list[Explanation]:
    """Parse an explanations file for ``stage``. It holds references only, no
    numbers: the experiment's values are read from its results files."""
    raw = yaml.safe_load(text)
    try:
        _keys("explanations file", raw, {"explanations_version", "stage", "explanations"})
        if raw["explanations_version"] != 1:
            raise CriterionError(f"unsupported explanations_version {raw['explanations_version']!r}")
        if raw["stage"] != stage.name:
            raise CriterionError(f"the explanations file is for stage {raw['stage']!r}, not {stage.name!r}")
        out = []
        for i, e in enumerate(raw["explanations"] or []):
            _keys(f"explanations[{i}]", e, _EXPLANATION_KEYS)
            if e["metric"] not in criterion.metrics:
                raise CriterionError(f"explanations[{i}]: unknown metric {e['metric']!r}")
            if e["deviation"] not in criterion.deviations:
                raise CriterionError(f"explanations[{i}]: {e['deviation']!r} is not a deviation the "
                                     f"criterion registers ({sorted(criterion.deviations)})")
            if not str(e["investigation"]).strip() or not str(e["experiment_sweep"]).strip():
                raise CriterionError(f"explanations[{i}] needs an investigation and an experiment_sweep")
            out.append(Explanation(e["metric"], e["category"], int(e["k"]), e["deviation"],
                                   str(e["experiment_sweep"]), " ".join(str(e["investigation"]).split())))
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, CriterionError):
            raise
        raise CriterionError(f"malformed explanations file: {exc!r}") from exc
    labels = [e.label for e in out]
    if len(set(labels)) != len(labels):
        raise CriterionError("a value is explained more than once; one deviation per value")
    return out


def load_explanations(path: Path, criterion: Criterion, stage: Stage) -> list[Explanation]:
    return parse_explanations(Path(path).read_text(), criterion, stage)


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in d.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            out.update(_flatten(value, path + "."))
        else:
            out[path] = value
    return out


def _config_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    fa, fb = _flatten(a), _flatten(b)
    return {p: (fa.get(p), fb.get(p)) for p in sorted(set(fa) | set(fb)) if fa.get(p) != fb.get(p)}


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
    explanations: list[dict[str, Any]] = field(default_factory=list)

    def failures(self) -> list[str]:
        out = [f"{r['metric']} k={r['k']} mean" for r in self.per_k if r["verdict"] == "FAIL"]
        out += [f"{r['metric']} {r['category']} k={r['k']}" for r in self.per_category if r["verdict"] == "FAIL"]
        return out


def _verdict(mean: float, ref: Ref, tol: float) -> str:
    return "PASS" if abs(mean - ref[0]) <= tol + 1e-9 else "FAIL"


def compare(results: Sequence[Mapping[str, Any]], criterion: Criterion, stage: Stage | str, *,
            exploratory: bool = False,
            explanations: Sequence[Explanation] = (),
            experiments: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
            dev_categories: Sequence[str] | None = None,
            fingerprint: Callable[[str], Mapping[str, str | None]] = code_fingerprint,
            ) -> Comparison:
    """Check the results against one stage's setting and rule.

    ``explanations`` claim that FAIL values are explained by one registered
    deviation each; ``experiments`` maps each claim's ``experiment_sweep`` to
    that controlled experiment's results. ``dev_categories`` defaults to the
    MVTec AD DEV split; ``fingerprint`` compares the experiment's code with the
    stage's.
    """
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

    explained = _evaluate_explanations(
        explanations, experiments or {}, c, st, by_cell, per_k, per_category, exploratory=exploratory,
        dev=tuple(dev_categories) if dev_categories is not None else _dev_split(c), fingerprint=fingerprint,
        stage_commits=head["git_commits"])

    judged = [r["verdict"] for r in per_k + per_category if r["verdict"] != "NO REFERENCE"]
    referenced_undefined = any(undefined[m] for m in st.referenced_metrics())
    if missing or referenced_undefined or "INCOMPLETE" in judged:
        outcome = "INCOMPLETE"
    elif all(v == "PASS" for v in judged):
        outcome = "PASS"
    elif "FAIL" not in judged:
        outcome = PASS_EXPLAINED
    else:
        outcome = "FAIL"
    env = {
        "gpu": sorted({str(r["environment"].get("gpu")) for r in by_cell.values()}),
        "torch": sorted({str(r["environment"].get("torch")) for r in by_cell.values()}),
        "device": sorted({str(r["environment"].get("device")) for r in by_cell.values()}),
    }
    prov = {"exploratory": head["exploratory"], "git_commits": head["git_commits"],
            "n_exploratory_inputs": head["n_exploratory_inputs"]}
    return Comparison(c, st, outcome, per_k, per_category, missing, undefined, prov, env, len(by_cell),
                      explained)


def _dev_split(c: Criterion) -> tuple[str, ...]:
    from fsad.data.splits import load_mvtec_split

    assert c.experiment_scope == "mvtec_dev"
    return tuple(load_mvtec_split().dev)


def _evaluate_explanations(explanations, experiments, c, st, by_cell, per_k, per_category, *,
                           exploratory, dev, fingerprint, stage_commits) -> list[dict[str, Any]]:
    """Check each claimed explanation; reclassify the FAIL it explains if it holds.

    Input errors (a claim about a value that is not a FAIL, or an experiment
    with no results given) raise. A claim whose experiment breaks the protocol,
    or does not bring the value within tolerance, is recorded with the reason,
    and the value stays FAIL.
    """
    out = []
    for e in explanations:
        if e.category is None:
            row = next((r for r in per_k if r["metric"] == e.metric and r["k"] == e.k), None)
            needed = st.categories
        else:
            row = next((r for r in per_category if r["metric"] == e.metric and r["category"] == e.category
                        and r["k"] == e.k), None)
            needed = (e.category,)
        if row is None:
            raise SanityInputError(f"explanation for {e.label}: no such value in stage {st.name}")
        if row["verdict"] != "FAIL":
            raise SanityInputError(f"explanation for {e.label}: the value is {row['verdict']}; "
                                   "only a FAIL can be explained")
        if e.experiment_sweep not in experiments:
            raise SanityInputError(f"explanation for {e.label}: no results given for {e.experiment_sweep}")
        dev_ = c.deviations[e.deviation]
        tol = row["tolerance"]
        rec: dict[str, Any] = {
            "value": e.label, "metric": e.metric, "category": e.category, "k": e.k,
            "deviation": e.deviation, "adr": dev_.adr, "override": dev_.override,
            "experiment_sweep": e.experiment_sweep, "investigation": e.investigation,
            "stage_mean": row["mean"], "ref_mean": row["ref_mean"], "ref_std": row["ref_std"],
            "tolerance": tol, "experiment_mean": None, "experiment_diff": None,
            "experiment_commits": [], "explained": False, "reason": None,
        }
        rec["reason"] = _check_experiment(rec, list(experiments[e.experiment_sweep]), e, dev_, c, st, by_cell,
                                          needed, exploratory=exploratory, dev=dev, fingerprint=fingerprint,
                                          stage_commits=stage_commits)
        if rec["reason"] is None:
            row["verdict"] = EXPLAINED
            row["explained_by"] = e.deviation
            rec["explained"] = True
        out.append(rec)
    return out


def _check_experiment(rec, exp, e, dev_, c, st, by_cell, needed, *, exploratory, dev, fingerprint,
                      stage_commits) -> str | None:
    """``None`` if the experiment explains the value, else why it does not."""
    m = e.metric
    if not exp:
        return "the experiment has no results"
    outside = sorted({r["category"] for r in exp} - set(dev))
    if outside:
        return f"not DEV only: the experiment ran on {', '.join(outside)}"
    not_dev = sorted(set(needed) - set(dev))
    if not_dev:
        return (f"the value covers non-DEV categories ({', '.join(not_dev)}), so a DEV-only "
                "experiment cannot recompute it")
    records = [_record(r, m) for r in exp]
    head = check_provenance(records, exploratory=exploratory, name=f"experiment {e.experiment_sweep}")
    rec["experiment_commits"] = head["git_commits"]
    if any(r.get("purpose") != "sanity_check" for r in exp):
        return "the experiment's purpose is not sanity_check"
    if len(head["git_commits"]) != 1 or len(stage_commits) != 1:
        return "the experiment and the stage must each come from exactly one commit"
    try:
        same_code = fingerprint(head["git_commits"][0]) == fingerprint(stage_commits[0])
    except ProvenanceError as exc:
        return f"cannot compare code fingerprints: {exc}"
    if not same_code:
        return (f"different code: the experiment ran at {head['git_commits'][0][:12]}, whose code "
                f"differs from the stage's {stage_commits[0][:12]}")
    by_exp: dict[tuple[str, int, int], Mapping[str, Any]] = {}
    for r in exp:
        cell = (r["category"], int(r["k"]), int(r["seed"]))
        if cell in by_exp:
            return f"two experiment results for {cell}"
        by_exp[cell] = r
    cells = [(cat, e.k, s) for cat in needed for s in st.runs]
    absent = [cell for cell in cells if cell not in by_exp]
    if absent:
        return f"the experiment lacks {len(absent)} result(s) the value needs, e.g. {absent[0]}"
    expected = {path: value for path, value in dev_.override.items()}
    for cell in cells:
        ours, theirs = by_cell[cell], by_exp[cell]
        diff = _config_diff(ours["config"], theirs["config"])
        if set(diff) != set(expected) or any(diff[p][1] != v for p, v in expected.items()):
            return (f"{cell}: the config differs from the stage's in {sorted(diff) or 'nothing'}, "
                    f"not exactly in the override of {e.deviation} ({expected})")
        for key in ("support_sha256", "data_config_sha256", "eval_config_sha256"):
            if ours.get(key) != theirs.get(key):
                return f"{cell}: {key} differs from the stage's"
        if theirs["metrics"].get(m) is None:
            return f"{cell}: {m} is undefined in the experiment"
    if e.category is None:
        run_means = [aggregate_results([_record(by_exp[(cat, e.k, s)], m) for cat in needed], m, "mean",
                                       exploratory=exploratory)["value"] for s in st.runs]
        value = summarise(run_means, name=f"experiment {m} k={e.k}").mean
    else:
        value = summarise_results([_record(by_exp[cell], m) for cell in cells], m,
                                  exploratory=exploratory)["mean"]
    rec["experiment_mean"] = value
    rec["experiment_diff"] = value - rec["ref_mean"]
    if abs(value - rec["ref_mean"]) > rec["tolerance"] + 1e-9:
        return (f"with {e.deviation} switched the value is {value:.2f}, still outside "
                f"{rec['ref_mean']:.1f} ± {rec['tolerance']:.2f}")
    return None


# --------------------------------------------------------------------- verdict file and gate

def verdict_record(cmp: Comparison, *, criterion_path: Path,
                   fingerprint: Callable[[str], dict[str, str | None]] = code_fingerprint,
                   explanations_path: Path | None = None,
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
        "explanations_file": None if explanations_path is None else str(explanations_path),
        "explanations_sha256": None if explanations_path is None else sha256_file(Path(explanations_path)),
        "explained": [{k: x[k] for k in ("value", "deviation", "experiment_sweep", "experiment_commits",
                                          "experiment_mean", "explained", "reason")}
                      for x in cmp.explanations],
    }


def check_passed_report(
    path: Path, *, stage: str | None = None,
    fingerprint: Mapping[str, str | None] | Callable[[], Mapping[str, str | None]] | None = None,
) -> dict[str, Any]:
    """Raise :class:`GateError` unless ``path`` is a PASS (or PASS WITH EXPLAINED
    DEVIATIONS) verdict that can gate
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
    if v.get("outcome") not in PASSING_OUTCOMES:
        problems.append(f"outcome is {v.get('outcome')!r}, not PASS or {PASS_EXPLAINED}")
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
                  explanations_path: Path | None = None,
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
    if explanations_path is not None:
        lines.append(f"- Explanations: `{explanations_path}`, SHA-256 {sha256_file(Path(explanations_path))}, "
                     f"{len(cmp.explanations)} claim(s).")
    lines += ["", f"Rule: |ours − theirs| ≤ max({c.std_multiplier:g} × their std, "
                  f"{c.floor_points:g} points), two-sided, in %. Ours is the mean over runs "
                  f"{list(st.runs)}; at the mean level, of the per-run mean over "
                  f"{len(st.categories)} categories. NO REFERENCE values do not enter the outcome. "
                  f"A FAIL becomes {EXPLAINED} only through a controlled DEV experiment that switches "
                  "exactly one registered deviation (see the criterion)."]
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
    if cmp.explanations:
        lines += ["", "## Explained deviations", "",
                  "Each claim, its controlled experiment and its result. A claim that does not hold "
                  "leaves the value FAIL.", ""]
        for x in cmp.explanations:
            result = EXPLAINED if x["explained"] else f"NOT EXPLAINED: {x['reason']}"
            lines += [
                f"### {x['value']}: {x['deviation']}", "",
                f"- Deviation: {x['adr']}; override {x['override']}.",
                f"- Experiment: `{x['experiment_sweep']}`, commit(s) "
                f"{', '.join(c[:12] for c in x['experiment_commits']) or '—'}.",
                f"- Stage value {_f(x['stage_mean'])}; with the deviation switched {_f(x['experiment_mean'])}; "
                f"theirs {x['ref_mean']:.1f} ± {x['ref_std']:.1f}, tolerance {x['tolerance']:.2f}.",
                f"- Investigation: {x['investigation']}",
                f"- Result: **{result}**", ""]
    lines += ["", "## Report provenance", "",
              f"- Written by `scripts/compare_sanity.py` at commit {report_provenance['git_commit']} "
              f"(dirty: {report_provenance['git_dirty']}, exploratory: {report_provenance['exploratory']}).",
              ""]
    return "\n".join(lines)
