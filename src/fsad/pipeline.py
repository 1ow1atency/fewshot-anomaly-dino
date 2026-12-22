"""One few-shot run, end to end, from a single config file.

load category -> draw support (ADR-011, manifest) -> cached features ->
patch-kNN detection -> metrics -> results JSON.

``scripts/run_fewshot.py`` is a thin command-line wrapper around
:func:`run_fewshot`. Everything a run depends on comes from the config (rule 3 of
``CLAUDE.md``). The only command-line input is ``--exploratory``, a label, not a
number.

Provenance and the dirty-tree rule (``CLAUDE.md`` §1, ADR-012):
:func:`~fsad.utils.provenance.run_provenance` is called **first**, before any
data is read or any weight is downloaded. Unless the run is declared
exploratory, a dirty or unknown working tree stops it there. The results file
records ``git_commit``, ``git_dirty`` and ``exploratory``. A run with randomly
initialised weights (``pretrained: false``, used by the smoke test) must be
declared exploratory, so it can never back a reported number.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import yaml

from fsad.data.mvtec import MVTecAD
from fsad.data.preprocess import PreprocessConfig, load_mask, preprocess
from fsad.data.samples import ANOMALOUS
from fsad.data.sampling import RunContext, draw_support
from fsad.data.visa import VisA
from fsad.eval.metrics import aupro, image_auroc, pixel_auroc
from fsad.eval.profiling import MemoryStats, measure_latency, track_peak_memory
from fsad.eval.resolution import prepare_pixel_metric_inputs
from fsad.features.backbones import load_extractor
from fsad.features.cache import build_or_load
from fsad.features.masking import MaskingConfig, dinov2_foreground_mask
from fsad.models.patch_knn import DetectorConfig, PatchKNNDetector
from fsad.utils.provenance import repo_root, run_provenance, sha256_file, utc_now_iso
from fsad.utils.seed import set_seed

__all__ = ["RESULTS_SCHEMA_VERSION", "ResultsExistError", "run_fewshot"]

RESULTS_SCHEMA_VERSION = 1


class ResultsExistError(FileExistsError):
    """A results file for this run already exists; it is never overwritten."""


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh)


def _resolve(path: str | Path) -> Path:
    """Config paths: absolute as given, otherwise relative to the repo root."""
    p = Path(path)
    return p if p.is_absolute() else repo_root() / p


def _device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _reader(dataset: str, data_cfg: Mapping[str, Any]) -> Any:
    if dataset == "mvtec":
        return MVTecAD.from_data_root(data_cfg["mvtec"]["subdir"])
    if dataset == "visa":
        v = data_cfg["visa"]
        return VisA.from_data_root(v["subdir"], v["split_csv"], expected_sha256=v["split_csv_sha256"])
    raise ValueError(f"run.dataset must be 'mvtec' or 'visa', got {dataset!r}")


def _metric_or_none(x: float) -> float | None:
    """JSON has no NaN. Undefined metrics are written as null and listed."""
    return None if np.isnan(x) else float(x)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)


def run_fewshot(config_path: Path | str, *, exploratory: bool = False) -> Path:
    """Run the config and return the path of the results JSON written."""
    t_start = time.perf_counter()
    provenance = run_provenance(exploratory=exploratory)       # first: ADR-012

    config_path = _resolve(config_path)
    cfg = _load_yaml(config_path)
    run, feat_cfg, out_cfg = cfg["run"], cfg["features"], cfg["output"]
    data_cfg_path = _resolve(cfg["data_config"])
    eval_cfg_path = _resolve(cfg["eval_config"])
    data_cfg = _load_yaml(data_cfg_path)["data"]
    sampling_cfg = _load_yaml(data_cfg_path)["sampling"]
    eval_full = _load_yaml(eval_cfg_path)
    eval_cfg, prof_cfg = eval_full["eval"], eval_full["profiling"]

    pretrained = bool(feat_cfg["pretrained"])
    if not pretrained and not exploratory:
        raise ValueError(
            "features.pretrained is false: randomly initialised weights are for "
            "tests only and need --exploratory, so the output can never back a "
            "reported result"
        )

    dataset, category = run["dataset"], run["category"]
    k, seed = int(run["k"]), int(run["seed"])
    set_seed(seed)
    device = _device(run["device"])

    preprocess_cfg = PreprocessConfig.from_mapping(feat_cfg["preprocess"])
    detector_cfg = DetectorConfig.from_mapping(cfg["detector"])
    backbone = feat_cfg["backbone"]
    masking_cfg = (MaskingConfig.from_mapping(feat_cfg["masking"])
                   if backbone.startswith("dinov2_") else None)
    if detector_cfg.masking and masking_cfg is None:
        raise ValueError(f"masking is defined for DINOv2 only (research plan 5.3), not {backbone}")

    # 1. Category and support draw (writes the manifest). Paths use the reader's
    #    dataset name ("mvtec_ad", "visa"), as manifests and caches do.
    reader = _reader(dataset, data_cfg)
    results_path = (_resolve(out_cfg["results_root"]) / reader.name / category / config_path.stem
                    / f"k{k}_seed{seed}.json")
    if results_path.exists():
        raise ResultsExistError(f"{results_path} exists; results are never overwritten")
    draw = draw_support(
        reader, category, k, seed,
        manifest_root=_resolve(sampling_cfg["manifest_root"]),
        context=RunContext(backbone=backbone, resolution=preprocess_cfg.size,
                           masking=detector_cfg.masking, config_path=config_path),
        exploratory=exploratory,
    )
    test = reader.samples(category, "test")

    # 2. Features, cached per category for every draw.
    extractor = load_extractor(backbone, pretrained=pretrained, options=feat_cfg["options"]).to(device)
    t0 = time.perf_counter()
    cache, built = build_or_load(
        list(reader.train_good(category)) + test, extractor, preprocess_cfg,
        cache_root=_resolve(feat_cfg["cache_root"]), dataset=reader.name, category=category,
        masking_cfg=masking_cfg, provenance=provenance, device=device,
    )
    t_features = time.perf_counter() - t0

    # 3. Detection.
    detector = PatchKNNDetector(detector_cfg, device=device)
    t0 = time.perf_counter()
    detector.fit([cache.get(s.relpath).features for s in draw.samples])
    t_bank = time.perf_counter() - t0

    pixel = bool(cfg["evaluate"]["pixel_metrics"])
    scores, labels, maps, masks, per_image = [], [], [], [], []
    t0 = time.perf_counter()
    # GPU memory only; on CPU the figure is None (not measured), never 0.
    tracker = (track_peak_memory(device) if device.type == "cuda"
               else contextlib.nullcontext([MemoryStats(None, None, None)]))
    with tracker as peak:
        for s in test:
            f = cache.get(s.relpath)
            score, _, amap = detector.score(f.features, f.grid, f.fg_mask, f.original_size)
            scores.append(score)
            labels.append(int(s.label))
            per_image.append({"relpath": s.relpath, "label": int(s.label),
                              "defect_type": s.defect_type, "score": score})
            if pixel:
                maps.append(amap)
                masks.append(load_mask(s.mask_path) if s.label == ANOMALOUS
                             else np.zeros(f.original_size, dtype=np.uint8))
    t_detect = time.perf_counter() - t0

    # 4. Metrics. Test labels are read here, for measurement only.
    metrics: dict[str, float | None] = {"image_auroc": _metric_or_none(image_auroc(labels, scores))}
    if pixel:
        m, a = prepare_pixel_metric_inputs(masks, maps, eval_cfg["pixel_metric_resolution"])
        metrics["pixel_auroc"] = _metric_or_none(pixel_auroc(m, a, n_bins=int(eval_cfg["pixel_auroc_bins"])))
        metrics["aupro"] = _metric_or_none(aupro(m, a, fpr_limit=float(eval_cfg["aupro_fpr_limit"])))
    undefined = sorted(key for key, v in metrics.items() if v is None)

    # 5. Latency of single-image inference from the image file: preprocess,
    #    extract, mask, score, map (research plan 3.1: batch 1, after warm-up).
    probe = test[0]

    def infer_one() -> None:
        img = preprocess(probe.image_path, preprocess_cfg)
        x = torch.from_numpy(img.array).unsqueeze(0).to(device)
        g = extractor(x)[0]
        h, w, d = g.shape
        flat = g.reshape(h * w, d)
        mask = (dinov2_foreground_mask(flat.cpu().numpy(), (h, w), masking_cfg)
                if detector_cfg.masking else None)
        detector.score(flat, (h, w), mask, img.info.original_size)

    latency = None
    if cfg["evaluate"]["profile_latency"]:
        latency = measure_latency(
            infer_one, warmup=int(prof_cfg["latency_warmup_runs"]),
            repeats=int(prof_cfg["latency_timed_runs"]),
            device=device if device.type == "cuda" else None,
        ).as_dict()

    payload = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "dataset": reader.name,
        "category": category,
        "k": k,
        "seed": seed,
        "strategy": draw.strategy,
        "git_commit": provenance["git_commit"],
        "git_dirty": provenance["git_dirty"],
        "exploratory": provenance["exploratory"],
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "config": cfg,
        "data_config_sha256": sha256_file(data_cfg_path),
        "eval_config_sha256": sha256_file(eval_cfg_path),
        "manifest_path": str(draw.manifest_path),
        "support_files": list(draw.support_files),
        "support_sha256": draw.support_sha256,
        "backbone": extractor.describe(),
        "pretrained": pretrained,
        "feature_cache": {
            "directory": str(cache.directory),
            "fingerprint": cache.metadata["fingerprint"],
            "built_this_run": built,
            "git_commit": cache.metadata["git_commit"],
            "exploratory": cache.metadata["exploratory"],
        },
        "pixel_metric_resolution": eval_cfg["pixel_metric_resolution"] if pixel else None,
        "metrics": metrics,
        "undefined_metrics": undefined,
        "n_test": len(test),
        "n_anomalous": int(sum(labels)),
        "per_image": per_image,
        "timing_s": {
            "features": t_features, "memory_bank": t_bank, "detection_all_test": t_detect,
            "total": time.perf_counter() - t_start,
        },
        "latency": latency,
        "memory": peak[0].as_dict(),
        "environment": {
            "device": str(device), "torch": torch.__version__, "numpy": np.__version__,
            "python": sys.version.split()[0], "platform": platform.platform(),
        },
        "created_utc": utc_now_iso(),
    }
    if results_path.exists():
        raise ResultsExistError(f"{results_path} appeared during the run; not overwriting")
    _atomic_write_json(results_path, payload)
    return results_path
