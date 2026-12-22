"""End-to-end smoke tests of scripts/run_fewshot.py on the synthetic datasets.

CPU only, no network, tiny resolution. WideResNet-50 runs with random weights
(``pretrained: false``, which requires --exploratory). The DINOv2 path runs with a
stand-in ViT patched into torch.hub, so the masking and cosine/mean-top-1% code
paths execute too.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
import yaml

from fsad.data.preprocess import PreprocessConfig
from fsad.data.sampling import SUPPORT_STRATEGIES, make_strategy
from fsad.features.augment import ANOMALYDINO_ANGLES
from fsad.features.policy import resolve_masking, resolve_rotation
from fsad.models.patch_knn import DetectorConfig, check_convention
from fsad.features.backbones import load_extractor
from fsad.pipeline import (
    PURPOSES,
    FeatureContext,
    ResultsExistError,
    execute_run,
    load_config,
    prepare_run,
    run_fewshot,
)
from fsad.utils.provenance import DirtyTreeError, repo_root, run_provenance
from tests.test_features import FakeViT

ROOT = repo_root()


def _write(path: Path, doc) -> Path:
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


@pytest.fixture
def env(tmp_path, monkeypatch, fake_mvtec, fake_visa):
    """Temp data/eval configs: manifests, caches and results all under tmp_path."""
    monkeypatch.setenv("DATA_ROOT", str(fake_mvtec.root.parent))
    data = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text())
    data["sampling"]["manifest_root"] = str(tmp_path / "manifests")
    data["data"]["visa"]["split_csv_sha256"] = None          # the fake split is not the official file
    ev = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text())
    ev["profiling"] = {"latency_warmup_runs": 1, "latency_timed_runs": 3}
    return {"tmp": tmp_path, "data": _write(tmp_path / "data.yaml", data),
            "eval": _write(tmp_path / "eval.yaml", ev)}


def _run_config(env, base: str, **run) -> Path:
    cfg = yaml.safe_load((ROOT / "configs" / "fewshot" / base).read_text())
    cfg["run"].update({"device": "cpu", **run})
    cfg["data_config"] = str(env["data"])
    cfg["eval_config"] = str(env["eval"])
    cfg["features"]["pretrained"] = False
    cfg["features"]["cache_root"] = str(env["tmp"] / "features")
    cfg["output"]["results_root"] = str(env["tmp"] / "runs")
    if base.startswith("wrn"):
        cfg["features"]["preprocess"].update(size=32, patch_multiple=16)
    else:
        cfg["features"]["preprocess"].update(size=28, patch_multiple=14)
    name = f"{Path(base).stem}_{run.get('dataset', 'mvtec')}_{run.get('category', 'bottle')}.yaml"
    return _write(env["tmp"] / name, cfg)


def test_script_end_to_end_under_a_minute(env):
    """The whole CLI, as a subprocess, on the fake MVTec copy."""
    cfg = _run_config(env, "wrn50_256.yaml", category="bottle", k=2, seed=1000)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_fewshot.py"), "--config", str(cfg), "--exploratory"],
        capture_output=True, text=True, cwd=ROOT, env={**os.environ}, timeout=120,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert elapsed < 60, f"smoke run took {elapsed:.1f}s"

    out = Path(re.search(r"results: (.+)", proc.stdout).group(1).strip())
    r = json.loads(out.read_text())
    assert out == env["tmp"] / "runs" / "mvtec_ad" / "bottle" / cfg.stem / "k2_seed1000.json"

    assert (r["dataset"], r["category"], r["k"], r["seed"], r["strategy"]) == ("mvtec_ad", "bottle", 2, 1000, "random")
    assert re.fullmatch(r"[0-9a-f]{40}", r["git_commit"])
    assert r["exploratory"] is True and r["pretrained"] is False
    assert r["config_sha256"] and r["config"]["features"]["backbone"] == "wide_resnet50_2"

    manifest = json.loads(Path(r["manifest_path"]).read_text())
    assert Path(r["manifest_path"]).parent == env["tmp"] / "manifests" / "mvtec_ad" / "bottle"
    assert manifest["support_files"] == r["support_files"] and len(r["support_files"]) == 2
    assert all(f.startswith("bottle/train/good/") for f in r["support_files"])
    assert manifest["exploratory"] is True

    assert r["n_test"] == 5 and r["n_anomalous"] == 3 and len(r["per_image"]) == 5
    assert not any(p["relpath"] in r["support_files"] for p in r["per_image"])
    for key in ("image_auroc", "pixel_auroc", "aupro"):
        v = r["metrics"][key]
        assert v is None or 0.0 <= v <= 1.0
    assert r["pixel_metric_resolution"] == "native"
    assert r["feature_cache"]["built_this_run"] is True
    assert r["latency"]["repeats"] == 3 and r["latency"]["median_ms"] > 0
    assert r["memory"]["peak_gpu_bytes"] is None              # CPU: not measured, not zero
    assert set(r["timing_s"]) == {"features", "support_views", "memory_bank", "detection_all_test", "total"}
    assert r["purpose"] == "experiment" and r["support_views"] is None
    assert r["settings"] == {
        "detector_convention": "anomalydino", "cache_dtype": "float16",
        "masking": {"policy": "none", "applied": False, "source": "policy none"},
        "rotation": {"policy": "none", "applied": False, "source": "policy none", "angles": None},
    }
    assert r["feature_cache"]["dtype"] == "float16"
    assert r["memory_bank_patches"] == 2 * 4 * 4              # 2 images, layer2 grid (stride 8) at 32 px


def test_second_draw_reuses_the_cache(env):
    a = json.loads(run_fewshot(_run_config(env, "wrn50_256.yaml", seed=1000), exploratory=True).read_text())
    b = json.loads(run_fewshot(_run_config(env, "wrn50_256.yaml", seed=1001, k=1), exploratory=True).read_text())
    assert a["feature_cache"]["built_this_run"] and not b["feature_cache"]["built_this_run"]
    assert a["feature_cache"]["directory"] == b["feature_cache"]["directory"]


def test_dinov2_path_with_masking_on_visa(env, monkeypatch):
    torch.manual_seed(0)
    monkeypatch.setattr(torch.hub, "load", lambda *a, **kw: FakeViT(dim=8))
    cfg = _run_config(env, "dinov2_vits14_448.yaml", dataset="visa", category="candle", k=3, seed=1004)
    r = json.loads(run_fewshot(cfg, exploratory=True).read_text())
    assert r["dataset"] == "visa"
    # "Masking on" = AnomalyDINO's table, which masks every VisA category (ADR-014).
    assert r["settings"]["masking"] == {"policy": "anomalydino_table", "applied": True,
                                        "source": "AnomalyDINO dd35b0f src/utils.py:190-191"}
    assert all(f.startswith("candle/Data/Images/Normal/") for f in r["support_files"])
    assert r["n_test"] == 4 and r["n_anomalous"] == 2
    assert r["backbone"]["name"] == "dinov2_vits14" and r["backbone"]["weights_sha256"] is None


def test_grayscale_category_runs(env):
    r = json.loads(run_fewshot(_run_config(env, "wrn50_256.yaml", category="grid"), exploratory=True).read_text())
    assert r["category"] == "grid" and r["n_test"] == 4


def test_dirty_tree_refused_before_anything_is_written(env, monkeypatch):
    monkeypatch.setattr("fsad.utils.provenance.git_is_dirty", lambda cwd=None: True)
    cfg = _run_config(env, "wrn50_256.yaml")
    with pytest.raises(DirtyTreeError):
        run_fewshot(cfg, exploratory=False)
    assert not (env["tmp"] / "manifests").exists() and not (env["tmp"] / "runs").exists()


def test_random_weights_need_exploratory(env, monkeypatch):
    monkeypatch.setattr("fsad.utils.provenance.git_is_dirty", lambda cwd=None: False)
    with pytest.raises(ValueError, match="pretrained is false"):
        run_fewshot(_run_config(env, "wrn50_256.yaml"), exploratory=False)
    assert not (env["tmp"] / "manifests").exists()


def test_masking_refused_for_wrn(env):
    cfg_path = _run_config(env, "wrn50_256.yaml")
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["detector"]["masking"] = "all"
    _write(cfg_path, cfg)
    with pytest.raises(ValueError, match="DINOv2 only"):
        run_fewshot(cfg_path, exploratory=True)


def test_reference_config_follows_the_table_on_mvtec(env, monkeypatch):
    """bottle is unmasked in AnomalyDINO's MVTec table, so the reference run does not mask it."""
    monkeypatch.setattr(torch.hub, "load", lambda *a, **kw: FakeViT(dim=8))
    r = json.loads(run_fewshot(_run_config(env, "dinov2_vits14_448.yaml"), exploratory=True).read_text())
    assert r["settings"]["masking"]["applied"] is False
    assert r["settings"]["masking"]["source"] == "AnomalyDINO dd35b0f src/utils.py:129-144"


def test_anomalydino_default_rotates_support_views(env, monkeypatch):
    """AnomalyDINO's default: every support image enters the bank as 8 rotated views."""
    monkeypatch.setattr(torch.hub, "load", lambda *a, **kw: FakeViT(dim=8))
    a = json.loads(run_fewshot(_run_config(env, "anomalydino_default.yaml", k=2), exploratory=True).read_text())
    assert a["purpose"] == "sanity_check"
    assert a["settings"]["rotation"] == {
        "policy": "agnostic", "applied": True, "angles": [float(x) for x in ANOMALYDINO_ANGLES],
        "source": "AnomalyDINO dd35b0f agnostic, src/utils.py:164-165,193-194",
    }
    sv = a["support_views"]
    assert sv["n_views_per_image"] == 8 and sv["images_built_this_run"] == 2
    assert a["memory_bank_patches"] == 2 * 8 * 2 * 2          # images x views x (2x2 grid at 28 px)
    assert a["feature_cache"]["dtype"] == "float32"
    assert all(f.startswith("bottle/train/good/") for f in a["support_files"])
    # AnomalyDINO's slice: run 0 at k=2 is the first two file names (src/detection.py:76).
    assert a["strategy"] == "anomalydino_slice" and a["seed"] == 0
    assert a["support_files"] == ["bottle/train/good/000.png", "bottle/train/good/001.png"]
    entries = sorted(Path(sv["directory"]).glob("*.json"))
    relpaths = {json.loads(e.read_text()).get("relpath") for e in entries} - {None}
    assert relpaths == set(a["support_files"])                 # only the drawn train/good images

    # Run 1 is the next slice: two new images, extracted; nothing shared with run 0.
    b = json.loads(run_fewshot(_run_config(env, "anomalydino_default.yaml", k=2, seed=1),
                               exploratory=True).read_text())
    assert b["support_files"] == ["bottle/train/good/002.png", "bottle/train/good/003.png"]
    assert b["support_views"]["images_built_this_run"] == 2
    # k=1, run 2 is image 2 again: its views are already cached.
    c = json.loads(run_fewshot(_run_config(env, "anomalydino_default.yaml", k=1, seed=2),
                               exploratory=True).read_text())
    assert c["support_files"] == ["bottle/train/good/002.png"]
    assert c["support_views"]["images_built_this_run"] == 0


def test_patchcore_baseline_runs_and_is_labelled(env):
    r = json.loads(run_fewshot(_run_config(env, "wrn50_256_patchcore_baseline.yaml"), exploratory=True).read_text())
    assert r["purpose"] == "baseline" and r["settings"]["detector_convention"] == "patchcore"


def test_convention_contradiction_refused_before_anything_is_written(env):
    cfg_path = _run_config(env, "wrn50_256_patchcore_baseline.yaml")
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["augmentation"]["rotation"] = "agnostic"               # PatchCore never rotates
    _write(cfg_path, cfg)
    with pytest.raises(ValueError, match="contradicts"):
        run_fewshot(cfg_path, exploratory=True)
    assert not (env["tmp"] / "manifests").exists() and not (env["tmp"] / "features").exists()


@pytest.mark.parametrize(("base", "purpose"), [
    ("dinov2_vits14_448.yaml", "experiment"),
    ("wrn50_256.yaml", "experiment"),
    ("wrn50_256_patchcore_baseline.yaml", "baseline"),
    ("dinov2_vits14_448_float32.yaml", "precision_check"),
    ("anomalydino_default.yaml", "experiment"),   # the sanity config relabelled
])
def test_slice_selection_refused_unless_sanity_check(env, base, purpose):
    """ADR-011 amendment: only sanity_check configs may use AnomalyDINO's slice."""
    cfg_path = _run_config(env, base, seed=0)
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["support"]["strategy"] = "anomalydino_slice"
    cfg["purpose"] = purpose
    _write(cfg_path, cfg)
    with pytest.raises(ValueError, match="only for purpose 'sanity_check'"):
        run_fewshot(cfg_path, exploratory=True)
    for d in ("manifests", "features", "runs"):
        assert not (env["tmp"] / d).exists()


def test_unknown_support_strategy_refused(env):
    cfg_path = _run_config(env, "wrn50_256.yaml")
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["support"]["strategy"] = "first_k"
    _write(cfg_path, cfg)
    with pytest.raises(ValueError, match="support.strategy"):
        run_fewshot(cfg_path, exploratory=True)


def test_unknown_purpose_refused(env):
    cfg_path = _run_config(env, "wrn50_256.yaml")
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["purpose"] = "demo"
    _write(cfg_path, cfg)
    with pytest.raises(ValueError, match="purpose"):
        run_fewshot(cfg_path, exploratory=True)


def _prepare(path):
    path, cfg = load_config(path)
    return prepare_run(cfg, path, exploratory=True)


def test_runs_share_one_feature_context(env):
    """One backbone load and one extraction serve every run with the same feature key."""
    loads = []

    def factory():
        loads.append(1)
        return load_extractor("wide_resnet50_2", pretrained=False, options={
            "layers": ["layer2", "layer3"], "patchsize": 3,
            "pretrain_embed_dimension": 1024, "target_embed_dimension": 1024})

    prov = run_provenance(exploratory=True)
    runs = [_prepare(_run_config(env, "wrn50_256.yaml", k=k, seed=s))
            for k, s in ((1, 1000), (2, 1001))]
    assert runs[0].feature_key == runs[1].feature_key
    ctx = FeatureContext(runs[0], prov, get_extractor=factory)
    first, second = (json.loads(execute_run(r, ctx, prov).read_text()) for r in runs)
    assert len(loads) == 1
    assert first["feature_cache"]["built_this_run"] is True
    assert second["feature_cache"]["built_this_run"] is False and second["timing_s"]["features"] == 0.0
    assert first["sweep"] is None and first["schema_version"] == 3
    assert ctx.directories == {Path(first["feature_cache"]["directory"])}


def test_prepare_writes_nothing_and_refuses_a_foreign_context(env):
    prov = run_provenance(exploratory=True)
    a = _prepare(_run_config(env, "wrn50_256.yaml"))
    b = _prepare(_run_config(env, "wrn50_256.yaml", category="grid"))
    for d in ("manifests", "features", "runs"):
        assert not (env["tmp"] / d).exists()
    with pytest.raises(ValueError, match="feature context"):
        execute_run(b, FeatureContext(a, prov), prov)


def test_results_are_never_overwritten(env):
    cfg = _run_config(env, "wrn50_256.yaml")
    run_fewshot(cfg, exploratory=True)
    with pytest.raises(ResultsExistError):
        run_fewshot(cfg, exploratory=True)


# ------------------------------------------------------------- configs

SHIPPED = {
    "dinov2_vits14_448.yaml": "experiment",
    "dinov2_vitb14_448.yaml": "experiment",
    "wrn50_256.yaml": "experiment",
    "wrn50_256_patchcore_baseline.yaml": "baseline",
    "anomalydino_default.yaml": "sanity_check",
    "anomalydino_default_672.yaml": "sanity_check",
    "dinov2_vits14_448_float32.yaml": "precision_check",
}


def _shipped(name):
    return yaml.safe_load((ROOT / "configs" / "fewshot" / name).read_text())


def test_every_shipped_config_is_listed():
    assert {p.name for p in (ROOT / "configs" / "fewshot").glob("*.yaml")} == set(SHIPPED)
    assert set(SHIPPED.values()) <= set(PURPOSES)


@pytest.mark.parametrize("name", sorted(SHIPPED))
def test_shipped_configs_parse_and_are_consistent(name):
    """Every shipped config resolves on every category of both datasets it could run on."""
    cfg = _shipped(name)
    assert cfg["purpose"] == SHIPPED[name] and cfg["features"]["pretrained"] is True
    assert cfg["features"]["cache_dtype"] in ("float16", "float32")
    PreprocessConfig.from_mapping(cfg["features"]["preprocess"])
    assert cfg["support"]["strategy"] in SUPPORT_STRATEGIES
    make_strategy(cfg["support"]["strategy"], purpose=cfg["purpose"], seed=cfg["run"]["seed"])
    # The slice is AnomalyDINO's; only sanity checks use it (ADR-011 amendment).
    assert (cfg["support"]["strategy"] == "anomalydino_slice") == (cfg["purpose"] == "sanity_check")
    for ds, cats in (("mvtec_ad", ["bottle", "screw", "hazelnut"]), ("visa", ["candle", "pcb4"])):
        for cat in cats:
            m = resolve_masking(cfg["detector"]["masking"], ds, cat)
            rot = resolve_rotation(cfg["augmentation"]["rotation"], ds, cat)
            check_convention(cfg["detector"]["convention"],
                             DetectorConfig.from_mapping(cfg["detector"], masking=m.applied),
                             rotation=rot.applied)


def test_every_shipped_config_keeps_our_decoder_and_pca_solver():
    """The AnomalyDINO switches (ADR-014) are for controlled experiments only;
    no shipped config turns them on."""
    for path in sorted((ROOT / "configs").rglob("*.yaml")):
        doc = yaml.safe_load(path.read_text()) or {}
        pre = doc.get("preprocess") or (doc.get("features") or {}).get("preprocess")
        if pre is not None:
            assert pre["decoder"] == "pil", path
        masking = (doc.get("features") or {}).get("masking")
        if masking is not None:
            assert (masking["pca_solver"], masking["pca_random_state"]) == ("full", None), path


def test_reference_config_uses_anomalydino_conventions():
    cfg = _shipped("dinov2_vits14_448.yaml")
    d = cfg["detector"]
    assert (d["metric"], d["k_neighbors"], d["image_score"], d["smoothing_sigma"]) == ("cosine", 1, "mean_top1p", 4)
    assert (d["convention"], d["masking"]) == ("anomalydino", "anomalydino_table")
    assert cfg["augmentation"]["rotation"] == "none" and cfg["features"]["cache_dtype"] == "float16"
    assert cfg["features"]["masking"] == {"threshold": 10, "kernel_size": 3, "border": 0.2,
                                          "center_keep_fraction": 0.35,
                                          "pca_solver": "full", "pca_random_state": None}
    assert cfg["features"]["preprocess"]["decoder"] == "pil"
    data = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text())
    assert cfg["features"]["preprocess"] == data["preprocess"]


def _without(cfg, *paths):
    import copy

    out = copy.deepcopy(cfg)
    for path in paths:
        *parents, leaf = path.split(".")
        node = out
        for p in parents:
            node = node[p]
        del node[leaf]
    return out


def test_wrn_configs_share_features_and_differ_only_in_scoring():
    shared, baseline = _shipped("wrn50_256.yaml"), _shipped("wrn50_256_patchcore_baseline.yaml")
    assert shared["features"]["options"] == {"layers": ["layer2", "layer3"], "patchsize": 3,
                                             "pretrain_embed_dimension": 1024, "target_embed_dimension": 1024}
    assert shared["features"] == baseline["features"]
    # RQ1c: the WRN experiment uses exactly the DINOv2 reference detector (ADR-014).
    ref = _shipped("dinov2_vits14_448.yaml")["detector"]
    assert _without(shared["detector"], "masking") == _without(ref, "masking")
    assert shared["detector"]["masking"] == "none"
    d = baseline["detector"]
    assert (d["convention"], d["metric"], d["image_score"], d["k_neighbors"], d["masking"]) == \
        ("patchcore", "sqeuclidean", "max", 1, "none")
    assert baseline["augmentation"]["rotation"] == "none"


def test_float32_config_differs_from_the_reference_only_in_cache_dtype():
    """ADR-014 planned check: the pair must stay identical apart from the dtype."""
    ref, f32 = _shipped("dinov2_vits14_448.yaml"), _shipped("dinov2_vits14_448_float32.yaml")
    assert (ref["features"]["cache_dtype"], f32["features"]["cache_dtype"]) == ("float16", "float32")
    assert _without(ref, "purpose", "features.cache_dtype") == _without(f32, "purpose", "features.cache_dtype")


def test_anomalydino_default_is_their_published_setting():
    """The 'AnomalyDINO-S (448)' rows of their Table 2 (arXiv 2405.14529v3): ViT-S/14 at 448,
    'agnostic' (sec. 3.2, sec. 4 Defaults; run_anomalydino.py:19,23,25), L2_normalized (:31),
    k 1 (:33), reference images the first/second/third k train samples (footnote 4;
    src/detection.py:76)."""
    cfg, ref = _shipped("anomalydino_default.yaml"), _shipped("dinov2_vits14_448.yaml")
    assert cfg["features"]["backbone"] == "dinov2_vits14" and cfg["features"]["preprocess"]["size"] == 448
    assert cfg["detector"]["masking"] == "anomalydino_table" and cfg["detector"]["convention"] == "anomalydino"
    assert cfg["augmentation"] == {"rotation": "agnostic", "angles": list(ANOMALYDINO_ANGLES)}
    assert cfg["run"]["dataset"] == "mvtec" and cfg["run"]["seed"] == 0 and cfg["run"]["k"] == 1
    assert cfg["support"] == {"strategy": "anomalydino_slice"}
    differ = ("purpose", "augmentation.rotation", "features.cache_dtype", "support.strategy", "run.seed")
    assert _without(cfg, *differ) == _without(ref, *differ)


def test_anomalydino_672_differs_from_448_only_in_resolution():
    """Their Table 2 reports AnomalyDINO-S at 448 and at 672; nothing else changes."""
    c448, c672 = _shipped("anomalydino_default.yaml"), _shipped("anomalydino_default_672.yaml")
    assert (c448["features"]["preprocess"]["size"], c672["features"]["preprocess"]["size"]) == (448, 672)
    assert _without(c448, "features.preprocess.size") == _without(c672, "features.preprocess.size")
