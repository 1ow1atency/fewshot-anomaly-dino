"""The sanity comparison reads its criterion from the doc and applies it exactly.

All results here are synthetic, built in the test; no measured number appears.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from fsad.eval.aggregate import UnreportableProvenanceError
from fsad.eval.sanity import (
    CriterionError,
    SanityInputError,
    compare,
    load_criterion,
    parse_criterion,
    render_report,
)
from fsad.sweep.spec import expand, load_sweep
from fsad.utils.provenance import repo_root

ROOT = repo_root()
DOC = ROOT / "docs" / "sanity_check.md"
C = "a" * 40


def _criterion_text(**changes) -> str:
    block = {
        "criterion_version": 1, "status": "Proposed", "approved_by": None, "approved_on": None,
        "metric": "image_auroc",
        "setting": {"purpose": "sanity_check", "dataset": "mvtec_ad", "backbone": "dinov2_vits14",
                    "resolution": 448, "support_strategy": "anomalydino_slice",
                    "rotation": "agnostic", "masking": "anomalydino_table"},
        "grid": {"categories": ["bottle", "screw"], "k": [1, 2], "runs": [0, 1]},
        "reference": {"source": "test", "mean_over_categories": {1: {"mean": 90.0, "std": 0.4},
                                                                 2: {"mean": 95.0, "std": 0.1}},
                      "per_category": {}},
        "tolerance": {"std_multiplier": 2.0, "floor_points": 0.5},
    }
    for path, value in changes.items():
        node = block
        *parents, leaf = path.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return ("# test\n<!-- sanity-criterion:begin -->\n```yaml\n" + yaml.safe_dump(block)
            + "```\n<!-- sanity-criterion:end -->\n")


def _result(cat, k, seed, auroc, **over):
    r = {
        "purpose": "sanity_check", "dataset": "mvtec_ad", "category": cat, "k": k, "seed": seed,
        "strategy": "anomalydino_slice", "backbone": {"name": "dinov2_vits14"},
        "config": {"features": {"preprocess": {"size": 448}}},
        "settings": {"rotation": {"policy": "agnostic"}, "masking": {"policy": "anomalydino_table"}},
        "metrics": {"image_auroc": auroc}, "git_commit": C, "git_dirty": False, "exploratory": False,
        "environment": {"gpu": "Tesla T4", "torch": "2.11.0+cu130", "device": "cuda:0"},
    }
    r.update(over)
    return r


def _grid(values):
    """values: {k: AUROC fraction for every category and run}."""
    return [_result(c, k, s, v) for k, v in values.items() for c in ("bottle", "screw") for s in (0, 1)]


CRIT = parse_criterion(_criterion_text())


def test_pass_within_tolerance_on_both_sides():
    out = compare(_grid({1: 0.9079, 2: 0.9455}), CRIT)          # +0.79 (tol 0.8), -0.45 (tol 0.5)
    assert out.outcome == "PASS" and [r["verdict"] for r in out.per_k] == ["PASS", "PASS"]
    assert out.per_k[0]["tolerance"] == pytest.approx(0.8) and out.per_k[1]["tolerance"] == 0.5
    assert out.per_k[0]["mean"] == pytest.approx(90.79) and out.per_k[0]["std"] == 0.0


@pytest.mark.parametrize("v2", [0.9449, 0.9551], ids=["below", "above"])
def test_fail_is_two_sided(v2):
    out = compare(_grid({1: 0.90, 2: v2}), CRIT)
    assert out.outcome == "FAIL" and [r["verdict"] for r in out.per_k] == ["PASS", "FAIL"]


def test_rule_comes_from_the_file():
    results = _grid({1: 0.90, 2: 0.9440})                        # 0.6 below at k=2
    assert compare(results, CRIT).outcome == "FAIL"
    loose = parse_criterion(_criterion_text(**{"tolerance.floor_points": 1.0}))
    assert compare(results, loose).outcome == "PASS"


def test_missing_or_undefined_results_are_incomplete_never_pass():
    results = _grid({1: 0.90, 2: 0.95})
    out = compare(results[:-1], CRIT)
    assert out.outcome == "INCOMPLETE" and out.missing == [("screw", 2, 1)]
    assert out.per_k[1]["verdict"] == "INCOMPLETE"
    results[0]["metrics"]["image_auroc"] = None
    out = compare(results, CRIT)
    assert out.outcome == "INCOMPLETE" and out.provenance["undefined"] == [("bottle", 1, 0)]


@pytest.mark.parametrize(("change", "match"), [
    (lambda r: r.update(purpose="experiment"), "only sanity_check"),
    (lambda r: r["config"]["features"]["preprocess"].update(size=672), "setting differs"),
    (lambda r: r.update(strategy="random"), "setting differs"),
    (lambda r: r["settings"]["rotation"].update(policy="none"), "setting differs"),
    (lambda r: r.update(category="cable"), "outside the criterion's grid"),
    (lambda r: r.update(seed=1), "two results"),
])
def test_foreign_results_are_refused(change, match):
    results = _grid({1: 0.90, 2: 0.95})
    change(results[0])
    with pytest.raises(SanityInputError, match=match):
        compare(results, CRIT)


def test_provenance_rule_applies():
    results = _grid({1: 0.90, 2: 0.95})
    results[3]["git_dirty"] = True
    with pytest.raises(UnreportableProvenanceError):
        compare(results, CRIT)
    assert compare(results, CRIT, exploratory=True).provenance["exploratory"] is True


def test_per_category_verdicts_only_where_a_reference_exists():
    out = compare(_grid({1: 0.90, 2: 0.95}), CRIT)
    assert {r["verdict"] for r in out.per_category} == {"NO REFERENCE"}
    crit = parse_criterion(_criterion_text(**{"reference.per_category": {
        "bottle": {1: {"mean": 90.0, "std": 0.1}}, "screw": {1: {"mean": 92.0, "std": 0.1}}}}))
    out = compare(_grid({1: 0.90, 2: 0.95}), crit)
    verdict = {(r["category"], r["k"]): r["verdict"] for r in out.per_category}
    assert verdict == {("bottle", 1): "PASS", ("screw", 1): "FAIL",
                       ("bottle", 2): "NO REFERENCE", ("screw", 2): "NO REFERENCE"}


@pytest.mark.parametrize(("text", "match"), [
    ("no block here", "exactly one"),
    (_criterion_text() + _criterion_text(), "exactly one"),
    (_criterion_text(status="Approved"), "approved_by"),
    (_criterion_text(status="Final"), "Proposed or Approved"),
    (_criterion_text(**{"grid.k": [1, 2, 4]}), "differ from grid"),
    (_criterion_text(**{"reference.per_category": {"cable": {1: {"mean": 1, "std": 0}}}}), "outside the grid"),
])
def test_malformed_criteria_are_refused(text, match):
    with pytest.raises(CriterionError, match=match):
        parse_criterion(text)


def test_report_states_status_and_preregistration(tmp_path):
    crit_path = tmp_path / "crit.md"
    crit_path.write_text(_criterion_text())
    out = compare(_grid({1: 0.90, 2: 0.95}), CRIT)
    prov = {"git_commit": C, "git_dirty": False, "exploratory": False}
    report = render_report(out, criterion_path=crit_path, results_dir=tmp_path, report_provenance=prov,
                           at_commit=lambda commit, rel: ("ok", CRIT))
    assert "**Outcome: PASS** (criterion status: Proposed; not yet approved)" in report
    assert "identical to the one used; status then: Proposed" in report
    assert "| 1 | 90.00 | 0.00 | 2 | 90.0 ± 0.4 | 0.00 | 0.80 | PASS |" in report
    assert "SANITY CHECK" in report and "NO REFERENCE" in report
    other = parse_criterion(_criterion_text(**{"tolerance.floor_points": 2.0}))
    report = render_report(out, criterion_path=crit_path, results_dir=tmp_path, report_provenance=prov,
                           at_commit=lambda commit, rel: ("ok", other))
    assert "DIFFERENT from the one used" in report
    report = render_report(out, criterion_path=crit_path, results_dir=tmp_path, report_provenance=prov,
                           at_commit=lambda commit, rel: ("absent", None))
    assert "absent (the criterion used was not committed there)" in report


def test_shipped_criterion_matches_the_sanity_sweep():
    """The doc's criterion and the sweep describe the same grid and setting."""
    crit = load_criterion(DOC)
    assert crit.status == "Proposed" and crit.metric == "image_auroc"
    spec = load_sweep(ROOT / "sweeps" / "sanity_anomalydino_448.yaml")
    assert crit.categories == spec.categories and crit.k == spec.k and crit.runs == spec.seeds
    cfg = expand(spec)[0].cfg
    assert crit.setting == {
        "purpose": spec.purpose, "dataset": "mvtec_ad", "backbone": cfg["features"]["backbone"],
        "resolution": cfg["features"]["preprocess"]["size"],
        "support_strategy": cfg["support"]["strategy"], "rotation": cfg["augmentation"]["rotation"],
        "masking": cfg["detector"]["masking"]}
    assert crit.per_category == {}


def test_script_end_to_end(tmp_path):
    sweep = tmp_path / "s.yaml"
    doc = yaml.safe_load((ROOT / "sweeps" / "sanity_anomalydino_448.yaml").read_text())
    doc.update(name="s", output={"sweep_root": str(tmp_path / "sweeps")})
    sweep.write_text(yaml.safe_dump(doc))
    results = tmp_path / "sweeps" / "s-exploratory" / "results"
    for r in _grid({1: 0.90, 2: 0.95}):
        p = results / r["category"] / f"k{r['k']}_seed{r['seed']}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r))
    crit = tmp_path / "crit.md"
    crit.write_text(_criterion_text())
    spec = importlib.util.spec_from_file_location("compare_sanity", ROOT / "scripts" / "compare_sanity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--sweep", str(sweep), "--criterion", str(crit), "--exploratory",
                     "--report-dir", str(tmp_path / "reports")]) == 0
    report = (tmp_path / "reports" / "s-exploratory.md").read_text()
    assert "**Outcome: PASS**" in report
