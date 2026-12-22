"""Compare sanity-check results with a pre-registered criterion.

The criterion lives in ``docs/sanity_check.md``, in a YAML block between
``<!-- sanity-criterion:begin -->`` and ``<!-- sanity-criterion:end -->``. This
module reads it from there; it holds no reference value or tolerance of its own.

Rule, as the block parameterises it: at each k, our mean over runs of the
per-run mean over categories (in percent) must lie within
``max(std_multiplier * ref_std, floor_points)`` of the reference mean, on either
side. Overall PASS needs every k to pass and the grid to be complete;
anything missing makes the outcome INCOMPLETE, never PASS. Per category, the
same rule applies where the criterion gives a reference, and the status is
``NO REFERENCE`` where it does not.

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
from fsad.utils.provenance import repo_root, sha256_file

__all__ = [
    "Comparison",
    "Criterion",
    "CriterionError",
    "SanityInputError",
    "compare",
    "criterion_at_commit",
    "load_criterion",
    "parse_criterion",
    "read_results",
    "render_report",
]

_BLOCK = re.compile(
    r"<!-- sanity-criterion:begin -->\s*```yaml\n(.*?)```\s*<!-- sanity-criterion:end -->", re.S)
_SETTING_KEYS = {"purpose", "dataset", "backbone", "resolution", "support_strategy", "rotation", "masking"}


class CriterionError(ValueError):
    """The criterion block is missing or malformed."""


class SanityInputError(ValueError):
    """The results do not belong to the setting the criterion describes."""


@dataclass(frozen=True)
class Criterion:
    raw: dict[str, Any]
    status: str
    metric: str
    setting: dict[str, Any]
    categories: tuple[str, ...]
    k: tuple[int, ...]
    runs: tuple[int, ...]
    source: str
    reference: dict[int, tuple[float, float]]
    per_category: dict[tuple[str, int], tuple[float, float]]
    std_multiplier: float
    floor_points: float

    def tolerance(self, ref_std: float) -> float:
        return max(self.std_multiplier * ref_std, self.floor_points)


def _ref(where: str, v: Any) -> tuple[float, float]:
    if not isinstance(v, Mapping) or set(v) != {"mean", "std"}:
        raise CriterionError(f"{where} must be {{mean, std}}, got {v!r}")
    mean, std = v["mean"], v["std"]
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (mean, std)) or std < 0:
        raise CriterionError(f"{where} has invalid numbers: {v!r}")
    return float(mean), float(std)


def parse_criterion(text: str) -> Criterion:
    """Parse the criterion block out of the markdown ``text``."""
    blocks = _BLOCK.findall(text)
    if len(blocks) != 1:
        raise CriterionError(f"expected exactly one sanity-criterion block, found {len(blocks)}")
    raw = yaml.safe_load(blocks[0])
    try:
        if raw["criterion_version"] != 1:
            raise CriterionError(f"unsupported criterion_version {raw['criterion_version']!r}")
        if raw["status"] not in ("Proposed", "Approved"):
            raise CriterionError(f"status must be Proposed or Approved, got {raw['status']!r}")
        if raw["status"] == "Approved" and not (raw.get("approved_by") and raw.get("approved_on")):
            raise CriterionError("an Approved criterion needs approved_by and approved_on")
        setting = dict(raw["setting"])
        if set(setting) != _SETTING_KEYS:
            raise CriterionError(f"setting must have exactly {sorted(_SETTING_KEYS)}")
        grid = raw["grid"]
        ks = tuple(int(k) for k in grid["k"])
        ref = {int(k): _ref(f"reference k={k}", v)
               for k, v in raw["reference"]["mean_over_categories"].items()}
        if set(ref) != set(ks):
            raise CriterionError(f"reference k {sorted(ref)} differ from grid k {sorted(ks)}")
        per_cat = {}
        for cat, by_k in (raw["reference"].get("per_category") or {}).items():
            for k, v in by_k.items():
                per_cat[(cat, int(k))] = _ref(f"per_category {cat} k={k}", v)
        tol = raw["tolerance"]
        crit = Criterion(
            raw=raw, status=raw["status"], metric=raw["metric"], setting=setting,
            categories=tuple(grid["categories"]), k=ks, runs=tuple(int(r) for r in grid["runs"]),
            source=" ".join(str(raw["reference"]["source"]).split()), reference=ref,
            per_category=per_cat, std_multiplier=float(tol["std_multiplier"]),
            floor_points=float(tol["floor_points"]),
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise CriterionError(f"malformed criterion block: {exc!r}") from exc
    unknown = {c for c, _ in crit.per_category} - set(crit.categories)
    if unknown:
        raise CriterionError(f"per_category names categories outside the grid: {sorted(unknown)}")
    return crit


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
    outcome: str                                   # PASS | FAIL | INCOMPLETE
    per_k: list[dict[str, Any]] = field(default_factory=list)
    per_category: list[dict[str, Any]] = field(default_factory=list)
    missing: list[tuple[str, int, int]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, list[str]] = field(default_factory=dict)
    n_results: int = 0


def compare(results: Sequence[Mapping[str, Any]], criterion: Criterion, *,
            exploratory: bool = False) -> Comparison:
    """Check the results against the criterion's setting and rule."""
    c, m = criterion, criterion.metric
    if not results:
        raise SanityInputError("no results to compare")
    by_cell: dict[tuple[str, int, int], Mapping[str, Any]] = {}
    for r in results:
        if r.get("purpose") != "sanity_check":
            raise SanityInputError(f"{r.get('category')} k={r.get('k')} seed={r.get('seed')}: "
                                   f"purpose {r.get('purpose')!r}; only sanity_check results are compared")
        got = _setting_of(r)
        if got != c.setting:
            diff = {k: (got[k], c.setting[k]) for k in got if got[k] != c.setting[k]}
            raise SanityInputError(f"{r['category']} k={r['k']} seed={r['seed']}: setting differs "
                                   f"from the criterion (got, expected): {diff}")
        cell = (r["category"], int(r["k"]), int(r["seed"]))
        if cell not in {(cat, k, s) for cat in c.categories for k in c.k for s in c.runs}:
            raise SanityInputError(f"result {cell} is outside the criterion's grid")
        if cell in by_cell:
            raise SanityInputError(f"two results for {cell}")
        by_cell[cell] = r
    expected = [(cat, k, s) for k in c.k for s in c.runs for cat in c.categories]
    missing = [cell for cell in expected if cell not in by_cell]
    undefined = [cell for cell, r in by_cell.items() if r["metrics"].get(m) is None]

    # Provenance (ADR-012) and purpose rules over every record, before any number.
    all_records = [_record(r, m) for r in by_cell.values()]
    head = check_provenance(all_records, exploratory=exploratory, name="sanity results")
    if check_purposes(all_records, name="sanity results")["purpose"] != "sanity_check":
        raise SanityInputError("only sanity_check results are compared")

    per_k = []
    for k in c.k:
        ref_mean, ref_std = c.reference[k]
        tol = c.tolerance(ref_std)
        row: dict[str, Any] = {"k": k, "ref_mean": ref_mean, "ref_std": ref_std, "tolerance": tol}
        run_means = []
        for s in c.runs:
            recs = [_record(by_cell[(cat, k, s)], m) for cat in c.categories if (cat, k, s) in by_cell]
            if len(recs) != len(c.categories) or any(rec[m] != rec[m] for rec in recs):
                run_means = None
                break
            run_means.append(aggregate_results(recs, m, "mean", exploratory=exploratory)["value"])
        if run_means is None:
            row.update(verdict="INCOMPLETE", mean=None, std=None, diff=None, n_runs=0)
        else:
            sm = summarise(run_means, name=f"{m} k={k} run means")
            diff = sm.mean - ref_mean
            row.update(mean=sm.mean, std=sm.std, diff=diff, n_runs=sm.n_used, run_means=run_means,
                       verdict="PASS" if abs(diff) <= tol + 1e-9 else "FAIL")
        per_k.append(row)

    per_category = []
    for cat in c.categories:
        for k in c.k:
            recs = [_record(by_cell[(cat, k, s)], m) for s in c.runs if (cat, k, s) in by_cell]
            row = {"category": cat, "k": k, "n_runs": len(recs)}
            complete = len(recs) == len(c.runs) and all(rec[m] == rec[m] for rec in recs)
            if complete:
                sm = summarise_results(recs, m, exploratory=exploratory)
                row.update(mean=sm["mean"], std=sm["std"])
            else:
                row.update(mean=None, std=None)
            ref = c.per_category.get((cat, k))
            if ref is None:
                row["verdict"] = "NO REFERENCE"
            elif not complete:
                row["verdict"] = "INCOMPLETE"
            else:
                row.update(ref_mean=ref[0], ref_std=ref[1], tolerance=c.tolerance(ref[1]))
                row["verdict"] = "PASS" if abs(row["mean"] - ref[0]) <= c.tolerance(ref[1]) + 1e-9 else "FAIL"
            per_category.append(row)

    verdicts = [row["verdict"] for row in per_k]
    if missing or undefined or "INCOMPLETE" in verdicts:
        outcome = "INCOMPLETE"
    else:
        outcome = "PASS" if all(v == "PASS" for v in verdicts) else "FAIL"
    env = {
        "gpu": sorted({str(r["environment"].get("gpu")) for r in by_cell.values()}),
        "torch": sorted({str(r["environment"].get("torch")) for r in by_cell.values()}),
        "device": sorted({str(r["environment"].get("device")) for r in by_cell.values()}),
    }
    prov = {"exploratory": head["exploratory"], "git_commits": head["git_commits"],
            "n_exploratory_inputs": head["n_exploratory_inputs"], "undefined": sorted(undefined)}
    return Comparison(c, outcome, per_k, per_category, missing, prov, env, len(by_cell))


def _f(x: float | None, nd: int = 2) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def render_report(cmp: Comparison, *, criterion_path: Path, results_dir: Path,
                  report_provenance: Mapping[str, Any],
                  at_commit: Callable[[str, str], tuple[str, Criterion | None]] = criterion_at_commit,
                  ) -> str:
    """The markdown report. States only what the numbers show."""
    c = cmp.criterion
    try:
        rel = str(Path(criterion_path).resolve().relative_to(repo_root()))
    except ValueError:
        rel = str(criterion_path)
    lines = [
        "# Sanity check report: AnomalyDINO MVTec AD few-shot table",
        "",
        "SANITY CHECK. Not a result of the research plan; AnomalyDINO's values are "
        f"theirs ({c.source}).",
        "",
        f"**Outcome: {cmp.outcome}**" + ("" if c.status == "Approved"
                                         else f" (criterion status: {c.status}; not yet approved)"),
        "",
        "## Inputs",
        "",
        f"- Results: `{results_dir}`, {cmp.n_results} files; expected "
        f"{len(c.categories) * len(c.k) * len(c.runs)}.",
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
    lines += ["", f"Rule: |ours − theirs| ≤ max({c.std_multiplier:g} × their std, "
                  f"{c.floor_points:g} points), at each k; image AUROC in %, mean over "
                  f"{len(c.categories)} categories per run, then mean over runs {list(c.runs)}.",
              "", "## Per k", "",
              "| k | ours mean | ours std | runs | theirs | difference | tolerance | verdict |",
              "|---|---|---|---|---|---|---|---|"]
    for row in cmp.per_k:
        lines.append(f"| {row['k']} | {_f(row['mean'])} | {_f(row['std'])} | {row['n_runs']} | "
                     f"{row['ref_mean']:.1f} ± {row['ref_std']:.1f} | {_f(row['diff'], 2)} | "
                     f"{row['tolerance']:.2f} | {row['verdict']} |")
    if cmp.missing:
        shown = ", ".join(f"{cat}/k{k}/run{s}" for cat, k, s in cmp.missing[:20])
        lines += ["", f"Missing results ({len(cmp.missing)}): {shown}"
                  + (" …" if len(cmp.missing) > 20 else "")]
    if cmp.provenance["undefined"]:
        lines += ["", f"Undefined {c.metric} ({len(cmp.provenance['undefined'])}): "
                      + ", ".join(f"{cat}/k{k}/run{s}" for cat, k, s in cmp.provenance["undefined"])]
    lines += ["", "## Per category", "",
              "Our mean ± std over runs (image AUROC, %). Verdict per category: "
              + ("NO REFERENCE where the criterion gives no per-category value."
                 if not c.per_category else "against the criterion's per-category values."),
              "", "| category | " + " | ".join(f"k={k}" for k in c.k) + " | verdicts |",
              "|---|" + "---|" * (len(c.k) + 1)]
    for cat in c.categories:
        rows = [r for r in cmp.per_category if r["category"] == cat]
        cells = [("—" if r["mean"] is None else f"{r['mean']:.2f} ± {r['std']:.2f}") for r in rows]
        verdicts = sorted({r["verdict"] for r in rows})
        lines.append(f"| {cat} | " + " | ".join(cells) + f" | {', '.join(verdicts)} |")
    lines += ["", "## Report provenance", "",
              f"- Written by `scripts/compare_sanity.py` at commit {report_provenance['git_commit']} "
              f"(dirty: {report_provenance['git_dirty']}, exploratory: {report_provenance['exploratory']}).",
              ""]
    return "\n".join(lines)
