"""The sanity comparison reads its criterion from the doc and applies it exactly.

All results here are synthetic, built in the test; no measured number appears.
"""

from __future__ import annotations

import copy
import importlib.util
import json

import pytest
import yaml

from fsad.data.splits import load_mvtec_split
from fsad.eval.aggregate import UnreportableProvenanceError
from fsad.eval.sanity import (
    CriterionError,
    GateError,
    SanityInputError,
    check_passed_report,
    compare,
    load_criterion,
    parse_criterion,
    parse_explanations,
    render_report,
    verdict_record,
)
from fsad.sweep.spec import expand, load_sweep
from fsad.utils.provenance import code_fingerprint, repo_root

ROOT = repo_root()
DOC = ROOT / "docs" / "sanity_check.md"
C = "a" * 40
SETTING = {"purpose": "sanity_check", "dataset": "mvtec_ad", "backbone": "dinov2_vits14",
           "resolution": 448, "support_strategy": "anomalydino_slice",
           "rotation": "agnostic", "masking": "anomalydino_table"}
CATS = ("bottle", "screw")


def _ref(mean, std):
    return {"mean": mean, "std": std}


def _block() -> dict:
    """Stage "mean": mean-level image AUROC and AU-PRO references. Stage "cat":
    per-category image AUROC references, requires "mean"."""
    return {
        "criterion_version": 2, "status": "Proposed", "approved_by": None, "approved_on": None,
        "metrics": ["image_auroc", "pixel_auroc", "aupro"],
        "tolerance": {"std_multiplier": 2.0, "floor_points": 0.5},
        "stages": {
            "mean": {
                "sweep": "s", "requires_pass": None, "setting": dict(SETTING),
                "grid": {"categories": list(CATS), "k": [1, 2], "runs": [0, 1]},
                "reference": {"source": "test", "per_category": {}, "mean_over_categories": {
                    "image_auroc": {1: _ref(90.0, 0.4), 2: _ref(95.0, 0.1)},
                    "aupro": {1: _ref(80.0, 0.0), 2: _ref(85.0, 0.0)}}},
            },
            "cat": {
                "sweep": "s_cat", "requires_pass": "mean", "setting": {**SETTING, "resolution": 672},
                "grid": {"categories": list(CATS), "k": [1, 2], "runs": [0, 1]},
                "reference": {"source": "test", "mean_over_categories": {}, "per_category": {
                    "image_auroc": {"bottle": {1: _ref(90.0, 0.1), 2: _ref(95.0, 3.0)},
                                    "screw": {1: _ref(92.0, 0.1), 2: _ref(95.0, 0.0)}}}},
            },
        },
        "explained_deviations": {"experiment_scope": "mvtec_dev", "deviations": {
            "dec": {"adr": "ADR-014 decoding", "override": {"features.preprocess.decoder": "opencv"}}}},
    }


def _text(block: dict) -> str:
    return ("# test\n<!-- sanity-criterion:begin -->\n```yaml\n" + yaml.safe_dump(block)
            + "```\n<!-- sanity-criterion:end -->\n")


def _with(**changes) -> str:
    block = _block()
    for path, value in changes.items():
        node = block
        *parents, leaf = path.split(".")
        for p in parents:
            node = node[p]
        if value is _DELETE:
            del node[leaf]
        else:
            node[leaf] = value
    return _text(block)


_DELETE = object()
CRIT = parse_criterion(_text(_block()))


def _result(cat, k, seed, auroc, *, aupro=None, pixel=0.97, size=448, **over):
    r = {
        "purpose": "sanity_check", "dataset": "mvtec_ad", "category": cat, "k": k, "seed": seed,
        "strategy": "anomalydino_slice", "backbone": {"name": "dinov2_vits14"},
        "config": {"features": {"preprocess": {"size": size, "decoder": "pil"}}},
        "support_sha256": f"s-{cat}-{k}-{seed}", "data_config_sha256": "d", "eval_config_sha256": "e",
        "settings": {"rotation": {"policy": "agnostic"}, "masking": {"policy": "anomalydino_table"}},
        "metrics": {"image_auroc": auroc, "pixel_auroc": pixel,
                    "aupro": {1: 0.80, 2: 0.85}[k] if aupro is None else aupro},
        "git_commit": C, "git_dirty": False, "exploratory": False,
        "environment": {"gpu": "Tesla T4", "torch": "2.11.0+cu130", "device": "cuda:0"},
    }
    r.update(over)
    return r


def _grid(values, **kw):
    """values: {k: image AUROC fraction for every category and run}; AU-PRO is at
    stage "mean"'s reference unless given."""
    return [_result(c, k, s, v, **kw) for k, v in values.items() for c in CATS for s in (0, 1)]


def _verdicts(out, level="per_k", metric="image_auroc"):
    return [r["verdict"] for r in getattr(out, level) if r["metric"] == metric]


# ----------------------------------------------------------------- the rule

def test_pass_within_tolerance_on_both_sides():
    out = compare(_grid({1: 0.9079, 2: 0.9455}), CRIT, "mean")   # +0.79 (tol 0.8), -0.45 (tol 0.5)
    assert out.outcome == "PASS" and _verdicts(out) == ["PASS", "PASS"]
    rows = [r for r in out.per_k if r["metric"] == "image_auroc"]
    assert rows[0]["tolerance"] == pytest.approx(0.8) and rows[1]["tolerance"] == 0.5
    assert rows[0]["mean"] == pytest.approx(90.79) and rows[0]["std"] == 0.0


@pytest.mark.parametrize("v2", [0.9449, 0.9551], ids=["below", "above"])
def test_fail_is_two_sided(v2):
    out = compare(_grid({1: 0.90, 2: v2}), CRIT, "mean")
    assert out.outcome == "FAIL" and _verdicts(out) == ["PASS", "FAIL"]
    assert out.failures() == ["image_auroc k=2 mean"]


def test_every_referenced_metric_counts():
    out = compare(_grid({1: 0.90, 2: 0.95}, aupro=0.80), CRIT, "mean")   # AU-PRO 85 expected at k=2
    assert _verdicts(out) == ["PASS", "PASS"] and _verdicts(out, metric="aupro") == ["PASS", "FAIL"]
    assert out.outcome == "FAIL" and out.failures() == ["aupro k=2 mean"]


def test_unreferenced_metric_is_reported_not_judged():
    out = compare(_grid({1: 0.90, 2: 0.95}, pixel=0.10), CRIT, "mean")
    assert out.outcome == "PASS"
    assert set(_verdicts(out, metric="pixel_auroc")) == {"NO REFERENCE"}
    assert [r["mean"] for r in out.per_k if r["metric"] == "pixel_auroc"] == [pytest.approx(10.0)] * 2


def test_rule_comes_from_the_file():
    results = _grid({1: 0.90, 2: 0.9440})                        # 0.6 below at k=2
    assert compare(results, CRIT, "mean").outcome == "FAIL"
    loose = parse_criterion(_with(**{"tolerance.floor_points": 1.0}))
    assert compare(results, loose, "mean").outcome == "PASS"


def test_per_category_stage():
    results = _grid({1: 0.90, 2: 0.95}, size=672)
    out = compare(results, CRIT, "cat")
    verdict = {(r["category"], r["k"]): r["verdict"] for r in out.per_category if r["metric"] == "image_auroc"}
    assert verdict == {("bottle", 1): "PASS", ("bottle", 2): "PASS",
                       ("screw", 1): "FAIL", ("screw", 2): "PASS"}
    assert out.outcome == "FAIL" and out.failures() == ["image_auroc screw k=1"]
    assert set(_verdicts(out)) == {"NO REFERENCE"}                 # no mean-level reference
    assert {r["verdict"] for r in out.per_category if r["metric"] == "aupro"} == {"NO REFERENCE"}


def test_missing_or_undefined_results_are_incomplete_never_pass():
    results = _grid({1: 0.90, 2: 0.95})
    out = compare(results[:-1], CRIT, "mean")
    assert out.outcome == "INCOMPLETE" and out.missing == [("screw", 2, 1)]
    assert _verdicts(out)[1] == "INCOMPLETE"
    results[0]["metrics"]["aupro"] = None                         # a referenced metric
    out = compare(results, CRIT, "mean")
    assert out.outcome == "INCOMPLETE" and out.undefined["aupro"] == [("bottle", 1, 0)]


def test_undefined_unreferenced_metric_does_not_block():
    results = _grid({1: 0.90, 2: 0.95})
    results[0]["metrics"]["pixel_auroc"] = None
    out = compare(results, CRIT, "mean")
    assert out.outcome == "PASS" and out.undefined["pixel_auroc"] == [("bottle", 1, 0)]


@pytest.mark.parametrize(("change", "match"), [
    (lambda r: r.update(purpose="experiment"), "only sanity_check"),
    (lambda r: r["config"]["features"]["preprocess"].update(size=672), "setting differs"),
    (lambda r: r.update(strategy="random"), "setting differs"),
    (lambda r: r["settings"]["rotation"].update(policy="none"), "setting differs"),
    (lambda r: r.update(category="cable"), "outside stage mean's grid"),
    (lambda r: r.update(seed=1), "two results"),
])
def test_foreign_results_are_refused(change, match):
    results = _grid({1: 0.90, 2: 0.95})
    change(results[0])
    with pytest.raises(SanityInputError, match=match):
        compare(results, CRIT, "mean")


def test_provenance_rule_applies():
    results = _grid({1: 0.90, 2: 0.95})
    results[3]["git_dirty"] = True
    with pytest.raises(UnreportableProvenanceError):
        compare(results, CRIT, "mean")
    assert compare(results, CRIT, "mean", exploratory=True).provenance["exploratory"] is True


@pytest.mark.parametrize(("text", "match"), [
    ("no block here", "exactly one"),
    (_text(_block()) + _text(_block()), "exactly one"),
    (_with(status="Approved"), "approved_by"),
    (_with(status="Final"), "Proposed or Approved"),
    (_with(criterion_version=1), "criterion_version"),
    (_with(**{"stages.mean.grid.k": [1, 2, 4]}), "differ from grid"),
    (_with(**{"stages.cat.reference.per_category.image_auroc.screw": _DELETE}), "not the grid's categories"),
    (_with(**{"stages.cat.reference.per_category.image_auroc.bottle": {1: _ref(1, 0)}}), "differ from grid k"),
    (_with(**{"stages.cat.reference.per_category": {"f1": {}}}), "not in the criterion's metrics"),
    (_with(**{"stages.cat.requires_pass": "nope"}), "unknown stage"),
    (_with(**{"stages.cat.sweep": "s"}), "same sweep"),
    (_with(**{"stages.cat.reference.per_category": {}}), "no reference value"),
    (_with(**{"stages.mean.setting.resolution": _DELETE}), "setting must have exactly"),
    (_with(extra=1), "criterion block must have exactly"),
    (_with(explained_deviations=_DELETE), "criterion block must have exactly"),
    (_with(**{"explained_deviations.experiment_scope": "anywhere"}), "experiment_scope"),
    (_with(**{"explained_deviations.deviations.dec.override": {}}), "non-empty override"),
])
def test_malformed_criteria_are_refused(text, match):
    with pytest.raises(CriterionError, match=match):
        parse_criterion(text)


def test_stage_is_picked_by_sweep_name():
    assert CRIT.stage_for_sweep("s_cat").name == "cat"
    with pytest.raises(CriterionError, match="no stage"):
        CRIT.stage_for_sweep("other")


# ----------------------------------------------------------------- report and verdict

def test_report_states_status_and_preregistration(tmp_path):
    crit_path = tmp_path / "crit.md"
    crit_path.write_text(_text(_block()))
    out = compare(_grid({1: 0.90, 2: 0.95}), CRIT, "mean")
    prov = {"git_commit": C, "git_dirty": False, "exploratory": False}
    report = render_report(out, criterion_path=crit_path, results_dir=tmp_path, report_provenance=prov,
                           at_commit=lambda commit, rel: ("ok", CRIT))
    assert "**Outcome: PASS** (criterion status: Proposed; not yet approved)" in report
    assert "identical to the one used; status then: Proposed" in report
    assert "| 1 | 90.00 | 0.00 | 2 | 90.0 ± 0.4 | 0.00 | 0.80 | PASS |" in report
    assert "## Pixel AUROC" in report and "| 1 | 97.00 | 0.00 | 2 | — | — | — | NO REFERENCE |" in report
    assert "SANITY CHECK" in report and "NO REFERENCE" in report
    other = parse_criterion(_with(**{"tolerance.floor_points": 2.0}))
    report = render_report(out, criterion_path=crit_path, results_dir=tmp_path, report_provenance=prov,
                           at_commit=lambda commit, rel: ("ok", other))
    assert "DIFFERENT from the one used" in report
    report = render_report(out, criterion_path=crit_path, results_dir=tmp_path, report_provenance=prov,
                           at_commit=lambda commit, rel: ("absent", None))
    assert "absent (the criterion used was not committed there)" in report


def test_report_lists_per_category_comparisons_and_the_gate(tmp_path):
    crit_path = tmp_path / "crit.md"
    crit_path.write_text(_text(_block()))
    out = compare(_grid({1: 0.90, 2: 0.95}, size=672), CRIT, "cat")
    prov = {"git_commit": C, "git_dirty": False, "exploratory": False}
    report = render_report(out, criterion_path=crit_path, results_dir=tmp_path, report_provenance=prov,
                           at_commit=lambda commit, rel: ("ok", CRIT), gate="NOT MET: test")
    assert "| screw | 1 | 90.00 ± 0.00 | 92.0 ± 0.1 | -2.00 | 0.50 | FAIL |" in report
    assert "- Required stage mean: NOT MET: test" in report
    assert "## Failed comparisons" in report and "- image_auroc screw k=1" in report


def _verdict(tmp_path, **over):
    crit_path = tmp_path / "crit.md"
    crit_path.write_text(_text(_block()))
    out = compare(_grid({1: 0.90, 2: 0.95}), CRIT, "mean")
    v = verdict_record(out, criterion_path=crit_path, fingerprint=lambda commit: {"src": "x" + commit[:3]})
    v.update(criterion_status="Approved")
    v.update(over)
    path = tmp_path / "s.json"
    path.write_text(json.dumps(v))
    return path, v


def test_verdict_record_names_commit_and_code(tmp_path):
    _, v = _verdict(tmp_path)
    assert v["outcome"] == "PASS" and v["stage"] == "mean" and v["sweep"] == "s"
    assert v["results_commits"] == [C] and v["code_fingerprint"] == {"src": "xaaa"}
    assert v["n_results"] == v["n_expected"] == 8 and v["failures"] == []


def test_gate_accepts_only_an_approved_clean_pass_for_the_same_code(tmp_path):
    path, _ = _verdict(tmp_path)
    assert check_passed_report(path, stage="mean", fingerprint={"src": "xaaa"})["outcome"] == "PASS"
    with pytest.raises(GateError, match="code differs"):
        check_passed_report(path, fingerprint={"src": "changed"})
    with pytest.raises(GateError, match="not 'cat'"):
        check_passed_report(path, stage="cat", fingerprint={"src": "xaaa"})
    for over, match in (({"outcome": "FAIL"}, "not PASS"), ({"outcome": "INCOMPLETE"}, "not PASS"),
                        ({"exploratory": True}, "exploratory"),
                        ({"criterion_status": "Proposed"}, "criterion status"),
                        ({"results_commits": [C, "b" * 40]}, "exactly one results commit"),
                        ({"code_fingerprint": None}, "exactly one results commit")):
        bad, _ = _verdict(tmp_path, **over)
        with pytest.raises(GateError, match=match):
            check_passed_report(bad, fingerprint={"src": "xaaa"})
    with pytest.raises(GateError, match="does not exist"):
        check_passed_report(tmp_path / "missing.json")


def test_gate_defaults_to_this_checkouts_code(tmp_path):
    path, _ = _verdict(tmp_path, code_fingerprint=code_fingerprint("HEAD"))
    check_passed_report(path)                                       # HEAD's own objects: passes


# ----------------------------------------------------------------- the shipped criterion

def _setting_of_sweep(spec):
    cfg = expand(spec)[0].cfg
    return {
        "purpose": spec.purpose, "dataset": "mvtec_ad", "backbone": cfg["features"]["backbone"],
        "resolution": cfg["features"]["preprocess"]["size"],
        "support_strategy": cfg["support"]["strategy"], "rotation": cfg["augmentation"]["rotation"],
        "masking": cfg["detector"]["masking"]}


def test_shipped_criterion_is_approved_and_matches_the_sweeps():
    crit = load_criterion(DOC)
    assert crit.status == "Approved" and crit.raw["approved_by"] == "Ali Ekram"
    assert str(crit.raw["approved_on"]) == "2026-12-23"
    assert crit.metrics == ("image_auroc", "pixel_auroc", "aupro")
    assert (crit.std_multiplier, crit.floor_points) == (2.0, 0.5)
    assert set(crit.stages) == {"stage_a", "stage_b"}
    for stage in crit.stages.values():
        spec = load_sweep(ROOT / "sweeps" / f"{stage.sweep}.yaml")
        assert spec.name == stage.sweep
        assert stage.categories == spec.categories and stage.k == spec.k and stage.runs == spec.seeds
        assert stage.setting == _setting_of_sweep(spec)


def test_stage_a_is_dev_only_per_category_against_table_6():
    st = load_criterion(DOC).stages["stage_a"]
    assert set(st.categories) == set(load_mvtec_split().dev) and st.requires_pass is None
    assert st.setting["resolution"] == 672 and "Table 6" in st.source
    assert st.mean_ref == {}
    assert {m for m, _, _ in st.category_ref} == {"image_auroc", "aupro"}      # no pixel AUROC there
    assert len(st.category_ref) == 2 * 8 * 5


def test_stage_b_is_all_categories_against_table_2_after_stage_a():
    crit = load_criterion(DOC)
    st = crit.stages["stage_b"]
    assert st.requires_pass == "stage_a" and len(st.categories) == 15 and st.setting["resolution"] == 448
    assert st.category_ref == {} and "Table 2" in st.source
    assert {m for m, _ in st.mean_ref} == {"image_auroc", "pixel_auroc", "aupro"}
    spec = load_sweep(ROOT / "sweeps" / f"{st.sweep}.yaml")
    required = crit.stages[st.requires_pass].sweep
    assert spec.requires_passed == (ROOT / "results" / "reports" / f"{required}.json",)


# ----------------------------------------------------------------- the script

def _sweep_file(tmp_path, source, name):
    doc = yaml.safe_load((ROOT / "sweeps" / source).read_text())
    doc.update(name=name, output={"sweep_root": str(tmp_path / "sweeps")}, requires_passed=[])
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def _write_results(tmp_path, name, results):
    base = tmp_path / "sweeps" / f"{name}-exploratory" / "results"
    for r in results:
        p = base / r["category"] / f"k{r['k']}_seed{r['seed']}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r))


def _script():
    spec = importlib.util.spec_from_file_location("compare_sanity", ROOT / "scripts" / "compare_sanity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_end_to_end(tmp_path):
    sweep = _sweep_file(tmp_path, "sanity_anomalydino_448.yaml", "s")
    _write_results(tmp_path, "s", _grid({1: 0.90, 2: 0.95}))
    crit = tmp_path / "crit.md"
    crit.write_text(_text(_block()))
    assert _script().main(["--sweep", str(sweep), "--criterion", str(crit), "--exploratory",
                           "--report-dir", str(tmp_path / "reports")]) == 0
    report = (tmp_path / "reports" / "s-exploratory.md").read_text()
    assert "**Outcome: PASS**" in report
    verdict = json.loads((tmp_path / "reports" / "s-exploratory.json").read_text())
    assert verdict["outcome"] == "PASS" and verdict["exploratory"] is True and verdict["stage"] == "mean"
    with pytest.raises(GateError, match="exploratory"):              # can never gate a stage
        check_passed_report(tmp_path / "reports" / "s-exploratory.json")


def test_script_states_the_required_stage(tmp_path):
    sweep = _sweep_file(tmp_path, "sanity_anomalydino_672_dev.yaml", "s_cat")
    _write_results(tmp_path, "s_cat", _grid({1: 0.90, 2: 0.95}, size=672))
    crit = tmp_path / "crit.md"
    crit.write_text(_text(_block()))
    assert _script().main(["--sweep", str(sweep), "--criterion", str(crit), "--exploratory",
                           "--report-dir", str(tmp_path / "reports")]) == 0
    report = (tmp_path / "reports" / "s_cat-exploratory.md").read_text()
    assert "- Required stage mean: NOT MET:" in report and "does not exist" in report
    assert "**Outcome: FAIL**" in report


def test_block_helpers_do_not_share_state():
    a, b = _block(), _block()
    a["stages"]["mean"]["grid"]["k"].append(4)
    assert b["stages"]["mean"]["grid"]["k"] == [1, 2] and copy.deepcopy(b) == _block()


# ----------------------------------------------------------------- explained deviations

DEV = ("bottle", "screw")
SAME_CODE = {"fingerprint": lambda commit: {"src": "same"}, "dev_categories": DEV}


def _expl(**over):
    e = {"metric": "image_auroc", "category": "screw", "k": 1, "deviation": "dec",
         "experiment_sweep": "sweeps/experiments/x.yaml", "investigation": "screw k=1 checked by hand"}
    e.update(over)
    return e


def _expl_text(*entries, stage="cat"):
    return yaml.safe_dump({"explanations_version": 1, "stage": stage, "explanations": list(entries)})


def _experiment(auroc=0.92, *, cats=("screw",), ks=(1,), decoder="opencv", commit=C, **over):
    out = []
    for cat in cats:
        for k in ks:
            for s_ in (0, 1):
                r = _result(cat, k, s_, auroc, size=672, git_commit=commit)
                r["config"]["features"]["preprocess"]["decoder"] = decoder
                r.update(over)
                out.append(r)
    return out


def _stage_cat():
    return _grid({1: 0.90, 2: 0.95}, size=672)          # screw k=1 fails: 90 vs 92 +- 0.5


def _cmp(explanations, experiment, **kw):
    expl = parse_explanations(_expl_text(*explanations), CRIT, CRIT.stages["cat"])
    return compare(_stage_cat(), CRIT, "cat", explanations=expl,
                   experiments={"sweeps/experiments/x.yaml": experiment}, **{**SAME_CODE, **kw})


def test_a_controlled_experiment_explains_a_fail():
    out = _cmp([_expl()], _experiment())
    row = next(r for r in out.per_category if r["category"] == "screw" and r["k"] == 1
               and r["metric"] == "image_auroc")
    assert row["verdict"] == "EXPLAINED DEVIATION" and row["explained_by"] == "dec"
    assert row["mean"] == pytest.approx(90.0)                     # the stage's own value is kept
    assert out.outcome == "PASS WITH EXPLAINED DEVIATIONS" and out.failures() == []
    (x,) = out.explanations
    assert x["explained"] and x["reason"] is None and x["experiment_mean"] == pytest.approx(92.0)


@pytest.mark.parametrize(("experiment", "kw", "reason"), [
    (_experiment(0.91), {}, "still outside"),
    (_experiment(cats=("screw", "cable")), {}, "not DEV only"),
    (_experiment(decoder="pil"), {}, "differs from the stage's in nothing"),
    (_experiment(commit="b" * 40), {"fingerprint": lambda c: {"src": c}}, "different code"),
    (_experiment(support_sha256="other"), {}, "support_sha256 differs"),
    (_experiment()[:1], {}, "lacks 1 result"),
    (_experiment(git_dirty=True), {"exploratory": True}, None),       # exploratory comparison: allowed
])
def test_an_experiment_that_breaks_a_rule_leaves_the_fail(experiment, kw, reason):
    out = _cmp([_expl()], experiment, **kw)
    (x,) = out.explanations
    if reason is None:
        assert x["explained"]
        return
    assert not x["explained"] and reason in x["reason"]
    assert out.outcome == "FAIL" and out.failures() == ["image_auroc screw k=1"]


def test_an_extra_config_difference_is_refused():
    exp = _experiment()
    for r in exp:
        r["config"]["features"]["preprocess"]["size"] = 448
    (x,) = _cmp([_expl()], exp).explanations
    assert not x["explained"] and "not exactly in the override" in x["reason"]


def test_a_dirty_experiment_cannot_back_a_real_verdict():
    with pytest.raises(UnreportableProvenanceError):
        _cmp([_expl()], _experiment(git_dirty=True))


def test_only_a_fail_can_be_explained():
    with pytest.raises(SanityInputError, match="only a FAIL"):
        _cmp([_expl(category="bottle")], _experiment(cats=("bottle",)))
    with pytest.raises(SanityInputError, match="no such value"):
        _cmp([_expl(category="wood")], _experiment())


def test_one_explained_fail_does_not_hide_another():
    results = _stage_cat()
    for r in results:
        if r["category"] == "bottle" and r["k"] == 1:
            r["metrics"]["image_auroc"] = 0.80                     # a second FAIL, unexplained
    expl = parse_explanations(_expl_text(_expl()), CRIT, CRIT.stages["cat"])
    out = compare(results, CRIT, "cat", explanations=expl,
                  experiments={"sweeps/experiments/x.yaml": _experiment()}, **SAME_CODE)
    assert out.outcome == "FAIL" and out.failures() == ["image_auroc bottle k=1"]


def test_a_mean_over_non_dev_categories_cannot_be_explained():
    results = _grid({1: 0.90, 2: 0.9440})                          # stage "mean" fails at k=2
    expl = parse_explanations(_expl_text(_expl(category=None, k=2), stage="mean"), CRIT, CRIT.stages["mean"])
    exp = [r for r in _experiment(0.95, cats=("bottle",), ks=(2,))]
    for r in exp:
        r["config"]["features"]["preprocess"]["size"] = 448
    out = compare(results, CRIT, "mean", explanations=expl, experiments={"sweeps/experiments/x.yaml": exp},
                  fingerprint=lambda c: {}, dev_categories=("bottle",))
    (x,) = out.explanations
    assert not x["explained"] and "non-DEV categories (screw)" in x["reason"]
    assert out.outcome == "FAIL"


@pytest.mark.parametrize(("text", "match"), [
    (_expl_text(_expl(deviation="tuning")), "not a deviation the criterion registers"),
    (_expl_text(_expl(), stage="mean"), "not 'cat'"),
    (_expl_text(_expl(), _expl()), "more than once"),
    (_expl_text(_expl(investigation=" ")), "needs an investigation"),
    (_expl_text(_expl(metric="f1")), "unknown metric"),
    (_expl_text({"metric": "image_auroc"}), "must have exactly the keys"),
])
def test_malformed_explanations_are_refused(text, match):
    with pytest.raises(CriterionError, match=match):
        parse_explanations(text, CRIT, CRIT.stages["cat"])


def test_explained_pass_unlocks_the_next_stage_and_is_reported(tmp_path):
    crit_path = tmp_path / "crit.md"
    crit_path.write_text(_text(_block()))
    out = _cmp([_expl()], _experiment())
    expl_path = tmp_path / "expl.yaml"
    expl_path.write_text(_expl_text(_expl()))
    v = verdict_record(out, criterion_path=crit_path, fingerprint=lambda c: {"src": "x"},
                       explanations_path=expl_path)
    assert v["outcome"] == "PASS WITH EXPLAINED DEVIATIONS" and v["explained"][0]["explained"] is True
    assert v["explanations_sha256"] and v["failures"] == []
    v.update(criterion_status="Approved")
    path = tmp_path / "v.json"
    path.write_text(json.dumps(v))
    assert check_passed_report(path, fingerprint={"src": "x"})["outcome"] == "PASS WITH EXPLAINED DEVIATIONS"
    prov = {"git_commit": C, "git_dirty": False, "exploratory": False}
    report = render_report(out, criterion_path=crit_path, results_dir=tmp_path, report_provenance=prov,
                           at_commit=lambda commit, rel: ("ok", CRIT), explanations_path=expl_path)
    assert "**Outcome: PASS WITH EXPLAINED DEVIATIONS**" in report
    assert "| screw | 1 | 90.00 ± 0.00 | 92.0 ± 0.1 | -2.00 | 0.50 | EXPLAINED DEVIATION |" in report
    assert "## Explained deviations" in report and "### image_auroc screw k=1: dec" in report
    assert "with the deviation switched 92.00" in report and "**EXPLAINED DEVIATION**" in report
    assert "Investigation: screw k=1 checked by hand" in report
    failed = _cmp([_expl()], _experiment(0.91))
    report = render_report(failed, criterion_path=crit_path, results_dir=tmp_path, report_provenance=prov,
                           at_commit=lambda commit, rel: ("ok", CRIT), explanations_path=expl_path)
    assert "**NOT EXPLAINED: with dec switched the value is 91.00" in report


def test_shipped_deviations_switch_real_config_keys():
    """Each registered override names keys the stage configs have, and its values
    are accepted by the code that reads them."""
    from fsad.data.preprocess import PreprocessConfig
    from fsad.features.masking import MaskingConfig
    from fsad.sweep.spec import apply_overrides

    crit = load_criterion(DOC)
    assert set(crit.deviations) == {"opencv_decoding", "randomized_pca"} and crit.experiment_scope == "mvtec_dev"
    for stage in crit.stages.values():
        cfg = expand(load_sweep(ROOT / "sweeps" / f"{stage.sweep}.yaml"))[0].cfg
        for d in crit.deviations.values():
            switched = apply_overrides(cfg, d.override)
            assert _config_diff_paths(cfg, switched) == set(d.override)
            PreprocessConfig.from_mapping(switched["features"]["preprocess"])
            MaskingConfig.from_mapping(switched["features"]["masking"])


def _config_diff_paths(a, b):
    from fsad.eval.sanity import _config_diff

    return set(_config_diff(a, b))


def test_script_applies_explanations(tmp_path):
    sweep = _sweep_file(tmp_path, "sanity_anomalydino_672_dev.yaml", "s_cat")
    _write_results(tmp_path, "s_cat", _stage_cat())
    exp_sweep = _sweep_file(tmp_path, "sanity_anomalydino_672_dev.yaml", "x")
    _write_results(tmp_path, "x", _experiment())
    crit = tmp_path / "crit.md"
    crit.write_text(_text(_block()))
    expl = tmp_path / "expl.yaml"
    expl.write_text(_expl_text(_expl(experiment_sweep=str(exp_sweep))))
    mod = _script()
    import fsad.eval.sanity as sanity_mod

    original = sanity_mod.compare
    try:                                  # synthetic commits: same code by construction
        mod.compare = lambda *a, **kw: original(*a, **{**kw, **SAME_CODE})
        assert mod.main(["--sweep", str(sweep), "--criterion", str(crit), "--exploratory",
                         "--report-dir", str(tmp_path / "reports"), "--explanations", str(expl)]) == 0
    finally:
        mod.compare = original
    report = (tmp_path / "reports" / "s_cat-exploratory.md").read_text()
    assert "**Outcome: PASS WITH EXPLAINED DEVIATIONS**" in report and "## Explained deviations" in report
    verdict = json.loads((tmp_path / "reports" / "s_cat-exploratory.json").read_text())
    assert verdict["explained"][0]["value"] == "image_auroc screw k=1" and verdict["explanations_file"]
