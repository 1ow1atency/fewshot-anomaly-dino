"""The precision-check comparison (ADR-014 item 9) on synthetic results files."""

from __future__ import annotations

import copy
import importlib.util
import json

import pytest

from fsad.eval.precision import PrecisionCompareError, compare_precision, staging_summary, timing_summary
from fsad.utils.provenance import repo_root


def _result(variant, k, seed, *, metrics, scores, built=False, commit="c" * 40):
    return {
        "purpose": "precision_check", "dataset": "mvtec_ad", "category": "screw", "k": k, "seed": seed,
        "git_commit": commit, "git_dirty": False, "exploratory": False,
        "sweep": {"name": "precision_check", "variant": variant, "sweep_sha256": "s" * 64},
        "config": {"features": {"cache_dtype": variant, "backbone": "dinov2_vits14"}, "run": {"k": k}},
        "support_sha256": f"sup-{k}-{seed}", "metrics": dict(metrics),
        "per_image": [{"relpath": f"test/{i}.png", "score": s} for i, s in enumerate(scores)],
        "feature_cache": {"built_this_run": built}, "timing_s": {"features": 80.0 if built else 0.0},
    }


def _pair(k, seed, d=(0.0, 0.0, 0.0), dscore=0.0, **kw):
    m32 = {"image_auroc": 0.70, "pixel_auroc": 0.95, "aupro": 0.80}
    m16 = {m: v + dv for (m, v), dv in zip(m32.items(), d)}
    return [_result("float32", k, seed, metrics=m32, scores=[0.10, 0.20, 0.30], **kw),
            _result("float16", k, seed, metrics=m16, scores=[0.10, 0.20 + dscore, 0.30])]


def test_differences_per_pair_and_maximum():
    results = _pair(1, 1000, (1e-4, -2e-6, 3e-5), 1e-3) + _pair(2, 1000, (-5e-4, 1e-6, 0.0), 2e-4)
    cmp = compare_precision(results)
    assert cmp["summary"]["n_pairs"] == 2 and cmp["criterion"] is None
    r0 = cmp["rows"][0]
    assert r0["image_auroc"]["diff"] == pytest.approx(1e-4)
    assert r0["score_abs_diff"]["max"] == pytest.approx(1e-3)
    assert r0["score_abs_diff"]["mean"] == pytest.approx(1e-3 / 3)
    s = cmp["summary"]
    assert s["image_auroc"]["max_abs_diff"] == pytest.approx(5e-4) and s["image_auroc"]["at"] == {"k": 2, "seed": 1000}
    assert s["pixel_auroc"]["max_abs_diff"] == pytest.approx(2e-6) and s["pixel_auroc"]["at"]["k"] == 1
    assert s["score_abs_diff"]["max"] == pytest.approx(1e-3) and s["score_abs_diff"]["at"]["k"] == 1


def test_an_undefined_metric_is_counted_not_skipped():
    results = _pair(1, 1000, (1e-4, 0, 0)) + _pair(2, 1000, (9e-4, 0, 0))
    results[3]["metrics"]["image_auroc"] = None                    # float16 of the k=2 pair
    s = compare_precision(results)["summary"]["image_auroc"]
    assert s["n_undefined"] == 1 and s["undefined_at"] == [{"k": 2, "seed": 1000}]
    assert s["max_abs_diff"] == pytest.approx(1e-4)               # over the defined pairs, said so


@pytest.mark.parametrize("break_it, match", [
    (lambda rs: rs.pop(), "without a partner"),
    (lambda rs: rs[1].update(support_sha256="other"), "different supports"),
    (lambda rs: rs[1]["per_image"].pop(), "different test images"),
    (lambda rs: rs[1]["config"]["features"].update(backbone="dinov2_vitb14"), "more than features.cache_dtype"),
    (lambda rs: rs[1].update(git_commit="d" * 40), "2 commits"),
    (lambda rs: rs[0].update(git_dirty=True), "ADR-012"),
    (lambda rs: rs[0].update(exploratory=True), "ADR-012"),
    (lambda rs: rs[0].update(purpose="experiment"), "not 'precision_check'"),
    (lambda rs: rs.append(copy.deepcopy(rs[0])), "appears twice"),
    (lambda rs: rs[0]["config"]["features"].update(cache_dtype="float16"), "does not match its variant"),
])
def test_invalid_pairings_are_refused(break_it, match):
    results = _pair(1, 1000)
    break_it(results)
    with pytest.raises(PrecisionCompareError, match=match):
        compare_precision(results)


def test_exploratory_comparison_accepts_dirty_results():
    results = _pair(1, 1000)
    results[0]["git_dirty"] = True
    assert compare_precision(results, exploratory=True)["provenance"]["exploratory"] is True


def test_timing_separates_cache_builds():
    results = _pair(1, 1000, built=True) + _pair(2, 1000)
    progress = [{"event": "sweep_start", "utc": "2026-12-31T22:00:00+00:00"}]
    for v, k, sec in (("float32", 1, 150.0), ("float32", 2, 60.0), ("float16", 1, 64.0), ("float16", 2, 62.0)):
        progress.append({"event": "run_done", "variant": v, "k": k, "seed": 1000, "seconds": sec})
    progress.append({"event": "sweep_end", "utc": "2026-12-31T22:05:36+00:00"})
    t = timing_summary(progress, results)
    assert t["sweep_seconds"] == 336.0
    assert t["run_seconds_all"] == {"n": 4, "min": 60.0, "median": 63.0, "max": 150.0}
    assert t["run_seconds_without_cache_build"]["n"] == 3
    assert t["cache_builds"] == [{"variant": "float32", "k": 1, "seed": 1000, "run_seconds": 150.0,
                                  "feature_seconds": 80.0}]


def test_staging_summary_drops_paths():
    rec = {"source": "archive", "ok": True, "started_utc": "2026-12-31T21:57:30+00:00",
           "finished_utc": "2026-12-31T21:59:00+00:00", "source_path": "/kaggle/input/datasets/someone/x/a.tar.xz",
           "found": {"archives": ["/kaggle/input/datasets/someone/x/a.tar.xz"], "trees": []},
           "archive_check": {"ok": True, "root": "/kaggle/input/datasets/someone/x/a.tar.xz"},
           "integrity": {"ok": True}, "integrity_inspected_images": True,
           "footprint": {"files": 3, "member_bytes": 10},
           "disk": {"checked_at": "/tmp", "free_bytes": 100, "required_bytes": 50}}
    s = staging_summary(rec)
    assert s["seconds"] == 90.0 and s["source"] == "archive" and s["n_trees_found"] == 0
    assert s["disk"] == {"checked_at": "/tmp", "free_bytes": 100, "required_bytes": 50}
    assert s["redaction"] is None
    rec["redaction"] = {"summary": "paths replaced"}
    assert staging_summary(rec)["redaction"] == {"summary": "paths replaced"}
    assert "someone" not in json.dumps(s)


def test_script_writes_both_report_files(tmp_path, monkeypatch):
    """End to end on a synthetic sweep directory (exploratory, so a dirty
    development tree does not matter)."""
    import yaml

    doc = yaml.safe_load((repo_root() / "sweeps" / "precision_check.yaml").read_text())
    doc["output"] = {"sweep_root": str(tmp_path / "sweeps")}
    sweep = tmp_path / "p.yaml"
    sweep.write_text(yaml.safe_dump(doc))
    d = tmp_path / "sweeps" / "precision_check-exploratory"
    for r in _pair(1, 1000, (1e-4, 0, 0), built=True):
        r["exploratory"] = True
        p = d / "results" / "mvtec_ad" / "screw" / r["sweep"]["variant"] / "k1_seed1000.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r))
    (d / "progress.jsonl").write_text("\n".join(json.dumps(e) for e in [
        {"event": "sweep_start", "utc": "2026-12-31T22:00:00+00:00"},
        {"event": "run_done", "variant": "float32", "k": 1, "seed": 1000, "seconds": 150.0},
        {"event": "run_done", "variant": "float16", "k": 1, "seed": 1000, "seconds": 60.0},
        {"event": "sweep_end", "utc": "2026-12-31T22:03:30+00:00"}]) + "\n")
    (d / "environment").mkdir()
    (d / "environment" / "20261231T215727Z.json").write_text(json.dumps({
        "created_utc": "x", "git_tag": "t", "git_commit": "c", "gpus": [{"name": "Tesla T4", "memory_gb": 15.64,
        "capability": "7.5", "index": 0}], "python": "3.13", "platform": "Linux",
        "torch": {"version": "2.11.0", "cuda_build": "13.0", "cudnn": 1}, "packages": {"numpy": "2.1.3"}}))
    spec = importlib.util.spec_from_file_location("compare_precision", repo_root() / "scripts" / "compare_precision.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "repo_root", lambda: tmp_path)
    assert mod.main(["--sweep", str(sweep), "--exploratory", "--report-dir", str(tmp_path / "reports")]) == 0
    md = (tmp_path / "reports" / "precision_check-exploratory.md").read_text()
    assert "None was pre-registered" in md and "Tesla T4" in md and "+1.00e-04" in md
    rec = json.loads((tmp_path / "reports" / "precision_check-exploratory.json").read_text())
    assert rec["criterion"] is None and len(rec["inputs"]) == 4
