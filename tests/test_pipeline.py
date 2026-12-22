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
from fsad.models.patch_knn import DetectorConfig
from fsad.pipeline import ResultsExistError, run_fewshot
from fsad.utils.provenance import DirtyTreeError, repo_root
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
    assert set(r["timing_s"]) == {"features", "memory_bank", "detection_all_test", "total"}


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
    assert r["dataset"] == "visa" and r["config"]["detector"]["masking"] is True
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
    cfg["detector"]["masking"] = True
    _write(cfg_path, cfg)
    with pytest.raises(ValueError, match="DINOv2 only"):
        run_fewshot(cfg_path, exploratory=True)


def test_results_are_never_overwritten(env):
    cfg = _run_config(env, "wrn50_256.yaml")
    run_fewshot(cfg, exploratory=True)
    with pytest.raises(ResultsExistError):
        run_fewshot(cfg, exploratory=True)


# ------------------------------------------------------------- configs

@pytest.mark.parametrize("name", ["dinov2_vits14_448.yaml", "dinov2_vitb14_448.yaml", "wrn50_256.yaml"])
def test_shipped_configs_parse(name):
    cfg = yaml.safe_load((ROOT / "configs" / "fewshot" / name).read_text())
    PreprocessConfig.from_mapping(cfg["features"]["preprocess"])
    DetectorConfig.from_mapping(cfg["detector"])
    assert cfg["features"]["pretrained"] is True


def test_reference_config_uses_anomalydino_conventions():
    cfg = yaml.safe_load((ROOT / "configs" / "fewshot" / "dinov2_vits14_448.yaml").read_text())
    d = cfg["detector"]
    assert (d["metric"], d["k_neighbors"], d["image_score"], d["smoothing_sigma"]) == ("cosine", 1, "mean_top1p", 4)
    assert cfg["features"]["masking"] == {"threshold": 10, "kernel_size": 3, "border": 0.2,
                                          "center_keep_fraction": 0.35}
    data = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text())
    assert cfg["features"]["preprocess"] == data["preprocess"]


def test_wrn_config_uses_patchcore_conventions():
    cfg = yaml.safe_load((ROOT / "configs" / "fewshot" / "wrn50_256.yaml").read_text())
    assert cfg["features"]["options"] == {"layers": ["layer2", "layer3"], "patchsize": 3,
                                          "pretrain_embed_dimension": 1024, "target_embed_dimension": 1024}
    assert (cfg["detector"]["metric"], cfg["detector"]["image_score"], cfg["detector"]["masking"]) == \
        ("sqeuclidean", "max", False)
