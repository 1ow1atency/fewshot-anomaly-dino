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

Labels a run carries (all from the config, all written to the results file):

- ``purpose``: one of :data:`~fsad.utils.purpose.PURPOSES`. Only
  ``experiment`` runs are cells of the research plan. ``baseline`` is the
  PatchCore-faithful WideResNet reference, ``sanity_check`` the reproduction of
  AnomalyDINO's published setting, and ``precision_check`` the float32
  counterpart of a float16 run.
- ``support.strategy``: how the support is chosen
  (``fsad.data.sampling.SUPPORT_STRATEGIES``). ``random`` is the seeded draw of
  ADR-011. ``anomalydino_slice`` is AnomalyDINO's sorted-file slice, with
  ``run.seed`` as their run index; it is refused unless ``purpose`` is
  ``sanity_check`` (ADR-011 amendment).
- ``detector.convention``: the scoring convention, checked against the
  detector fields (``fsad.models.patch_knn.CONVENTIONS``).
- ``detector.masking`` and ``augmentation.rotation``: policies, resolved per
  category (``fsad.features.policy``). The results file records the policy, the
  decision, and the table line it came from.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
import yaml

from fsad.data.mvtec import MVTecAD
from fsad.data.preprocess import PreprocessConfig, load_mask, preprocess
from fsad.data.samples import ANOMALOUS
from fsad.data.sampling import RunContext, draw_support, make_strategy
from fsad.data.visa import VisA
from fsad.eval.metrics import aupro, image_auroc, pixel_auroc
from fsad.eval.profiling import MemoryStats, measure_latency, track_peak_memory
from fsad.eval.resolution import prepare_pixel_metric_inputs
from fsad.features.backbones import FeatureExtractor, load_extractor
from fsad.features.cache import FeatureCache, build_or_load, build_or_load_support_views
from fsad.features.masking import MaskingConfig, dinov2_foreground_mask
from fsad.features.policy import resolve_masking, resolve_rotation
from fsad.models.patch_knn import DetectorConfig, PatchKNNDetector, check_convention
from fsad.utils.provenance import repo_root, run_provenance, sha256_file, utc_now_iso
from fsad.utils.purpose import PURPOSES, validate_purpose
from fsad.utils.seed import set_seed

__all__ = [
    "PURPOSES",
    "RESULTS_SCHEMA_VERSION",
    "FeatureContext",
    "PreparedRun",
    "ResultsExistError",
    "execute_run",
    "load_config",
    "prepare_run",
    "run_fewshot",
]

#: 3: adds ``sweep`` (null outside a sweep) and ``environment.gpu`` /
#: ``environment.torch_cuda``.
RESULTS_SCHEMA_VERSION = 3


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


@dataclass
class PreparedRun:
    """A config, validated and resolved for one run. Preparing writes nothing.

    Everything :func:`execute_run` needs is decided here, so that a sweep can
    validate every run of its grid before the first one starts.
    """

    config_path: Path
    """The config file the results will cite (and hash). It must exist when the
    run executes."""
    cfg: dict[str, Any]
    exploratory: bool
    purpose: str
    category: str
    k: int
    seed: int
    device: torch.device
    strategy: Any
    reader: Any
    pretrained: bool
    backbone: str
    backbone_options: dict[str, Any]
    preprocess_cfg: PreprocessConfig
    masking_cfg: MaskingConfig | None
    cache_dtype: str
    cache_root: Path
    masking: Any
    rotation: Any
    angles: list[float]
    detector_cfg: DetectorConfig
    convention: str
    data_cfg_path: Path
    eval_cfg_path: Path
    manifest_root: Path
    eval_cfg: dict[str, Any]
    prof_cfg: dict[str, Any]
    results_path: Path

    @property
    def dataset(self) -> str:
        """The reader's dataset name (``mvtec_ad``, ``visa``), as in paths."""
        return self.reader.name

    @property
    def extractor_key(self) -> tuple[Any, ...]:
        """Runs with equal keys can share one loaded backbone."""
        return (self.backbone, json.dumps(self.backbone_options, sort_keys=True),
                self.pretrained, str(self.device))

    @property
    def feature_key(self) -> tuple[Any, ...]:
        """Runs with equal keys read the same feature cache: same category,
        backbone, preprocessing (resolution), masking constants and dtype.
        Rotation does not change the cached features; rotated support views are
        cached per image and angle set, and shared the same way."""
        return (self.dataset, self.category, *self.extractor_key,
                json.dumps(asdict(self.preprocess_cfg), sort_keys=True),
                json.dumps(asdict(self.masking_cfg), sort_keys=True) if self.masking_cfg else None,
                self.cache_dtype, str(self.cache_root))


def load_config(config_path: Path | str) -> tuple[Path, dict[str, Any]]:
    """Resolve a config path (relative to the repo root) and parse it."""
    path = _resolve(config_path)
    return path, _load_yaml(path)


def prepare_run(
    cfg: Mapping[str, Any],
    config_path: Path,
    *,
    exploratory: bool,
    results_root: Path | None = None,
    results_label: str | None = None,
) -> PreparedRun:
    """Validate ``cfg`` and resolve everything a run needs, writing nothing.

    Refuses: an unknown purpose; random weights outside exploratory runs; a
    support strategy the purpose forbids (ADR-011 amendment); masking on a
    backbone without it; a policy or convention the detector contradicts.

    ``results_root`` defaults to the config's ``output.results_root`` and
    ``results_label`` to the config file's stem; the results file is
    ``{results_root}/{dataset}/{category}/{results_label}/k{k}_seed{seed}.json``.
    """
    cfg = dict(cfg)
    run, feat_cfg, out_cfg = cfg["run"], cfg["features"], cfg["output"]
    purpose = validate_purpose(cfg["purpose"])
    data_cfg_path = _resolve(cfg["data_config"])
    eval_cfg_path = _resolve(cfg["eval_config"])
    data_full = _load_yaml(data_cfg_path)
    eval_full = _load_yaml(eval_cfg_path)

    pretrained = bool(feat_cfg["pretrained"])
    if not pretrained and not exploratory:
        raise ValueError(
            "features.pretrained is false: randomly initialised weights are for "
            "tests only and need --exploratory, so the output can never back a "
            "reported result"
        )

    category = run["category"]
    k, seed = int(run["k"]), int(run["seed"])
    # Refused here, before anything is read or written, if the purpose forbids it.
    strategy = make_strategy(cfg["support"]["strategy"], purpose=purpose, seed=seed)

    preprocess_cfg = PreprocessConfig.from_mapping(feat_cfg["preprocess"])
    backbone = feat_cfg["backbone"]
    masking_cfg = (MaskingConfig.from_mapping(feat_cfg["masking"])
                   if backbone.startswith("dinov2_") else None)
    if cfg["detector"]["masking"] != "none" and masking_cfg is None:
        raise ValueError(f"masking is defined for DINOv2 only (research plan 5.3), not {backbone}")

    # Paths use the reader's dataset name ("mvtec_ad", "visa"), as manifests
    # and caches do.
    reader = _reader(run["dataset"], data_full["data"])
    masking = resolve_masking(cfg["detector"]["masking"], reader.name, category)
    rotation = resolve_rotation(cfg["augmentation"]["rotation"], reader.name, category)
    angles = [float(a) for a in cfg["augmentation"]["angles"]]
    detector_cfg = DetectorConfig.from_mapping(cfg["detector"], masking=masking.applied)
    convention = cfg["detector"]["convention"]
    check_convention(convention, detector_cfg, rotation=rotation.applied)

    root = Path(results_root) if results_root is not None else _resolve(out_cfg["results_root"])
    label = results_label if results_label is not None else Path(config_path).stem
    results_path = root / reader.name / category / label / f"k{k}_seed{seed}.json"

    return PreparedRun(
        config_path=Path(config_path), cfg=cfg, exploratory=exploratory, purpose=purpose,
        category=category, k=k, seed=seed, device=_device(run["device"]), strategy=strategy,
        reader=reader, pretrained=pretrained, backbone=backbone,
        backbone_options=dict(feat_cfg["options"] or {}), preprocess_cfg=preprocess_cfg,
        masking_cfg=masking_cfg, cache_dtype=feat_cfg["cache_dtype"],
        cache_root=_resolve(feat_cfg["cache_root"]), masking=masking, rotation=rotation,
        angles=angles, detector_cfg=detector_cfg, convention=convention,
        data_cfg_path=data_cfg_path, eval_cfg_path=eval_cfg_path,
        manifest_root=_resolve(data_full["sampling"]["manifest_root"]),
        eval_cfg=eval_full["eval"], prof_cfg=eval_full["profiling"], results_path=results_path,
    )


class FeatureContext:
    """The features of one category under one cache identity
    (:attr:`PreparedRun.feature_key`), shared by every run that has that key.

    Nothing is loaded or extracted until a run asks for it, so a sweep that
    finds every run of a category already done never touches its features.
    """

    def __init__(
        self,
        template: PreparedRun,
        provenance: Mapping[str, Any],
        get_extractor: Callable[[], FeatureExtractor] | None = None,
    ) -> None:
        self.key = template.feature_key
        self._template = template
        self._provenance = dict(provenance)
        self._get_extractor = get_extractor or (lambda: load_extractor(
            template.backbone, pretrained=template.pretrained,
            options=template.backbone_options).to(template.device))
        self._extractor: FeatureExtractor | None = None
        self._cache: FeatureCache | None = None
        self._test: list[Any] | None = None
        self._build: tuple[bool, float] | None = None
        self.directories: set[Path] = set()
        """Cache directories this context read or wrote (features, rotated views)."""

    @property
    def test(self) -> list[Any]:
        if self._test is None:
            self._test = self._template.reader.samples(self._template.category, "test")
        return self._test

    @property
    def extractor(self) -> FeatureExtractor:
        if self._extractor is None:
            self._extractor = self._get_extractor()
        return self._extractor

    @property
    def cache(self) -> FeatureCache:
        if self._cache is None:
            t = self._template
            t0 = time.perf_counter()
            self._cache, built = build_or_load(
                list(t.reader.train_good(t.category)) + self.test, self.extractor, t.preprocess_cfg,
                cache_root=t.cache_root, dataset=t.dataset, category=t.category,
                masking_cfg=t.masking_cfg, dtype=t.cache_dtype, provenance=self._provenance,
                device=t.device,
            )
            self._build = (built, time.perf_counter() - t0)
            self.directories.add(self._cache.directory)
        return self._cache

    def claim_build(self) -> tuple[bool, float]:
        """``(built, seconds)`` for the first run that asks, ``(False, 0.0)``
        after: the run that triggered extraction is the one that records it."""
        _ = self.cache
        claimed, self._build = self._build, (False, 0.0)
        assert claimed is not None
        return claimed


def execute_run(
    prepared: PreparedRun,
    features: FeatureContext,
    provenance: Mapping[str, Any],
    *,
    sweep: Mapping[str, Any] | None = None,
    t_start: float | None = None,
) -> Path:
    """Run one prepared config on shared features and write its results JSON.

    ``sweep`` is recorded in the results file (name, variant, sweep file hash)
    when the run is part of a sweep, and is ``null`` otherwise.
    """
    t_start = time.perf_counter() if t_start is None else t_start
    if features.key != prepared.feature_key:
        raise ValueError("feature context does not match the run's feature cache")
    if bool(provenance["exploratory"]) != prepared.exploratory:
        raise ValueError("provenance and run disagree on exploratory")
    results_path = prepared.results_path
    if results_path.exists():
        raise ResultsExistError(f"{results_path} exists; results are never overwritten")

    cfg = prepared.cfg
    reader, category = prepared.reader, prepared.category
    k, seed, device = prepared.k, prepared.seed, prepared.device
    detector_cfg, eval_cfg, prof_cfg = prepared.detector_cfg, prepared.eval_cfg, prepared.prof_cfg
    masking, rotation, angles = prepared.masking, prepared.rotation, prepared.angles
    masking_cfg, preprocess_cfg = prepared.masking_cfg, prepared.preprocess_cfg
    cache_dtype, convention, purpose = prepared.cache_dtype, prepared.convention, prepared.purpose
    config_path, pretrained = prepared.config_path, prepared.pretrained
    set_seed(seed)

    # 1. Support draw (ADR-011; writes the manifest).
    draw = draw_support(
        reader, category, k, seed,
        manifest_root=prepared.manifest_root,
        strategy=prepared.strategy,
        context=RunContext(backbone=prepared.backbone, resolution=preprocess_cfg.size,
                           masking=detector_cfg.masking, config_path=config_path),
        exploratory=prepared.exploratory,
    )
    test = features.test

    # 2. Features, cached per category for every draw (and shared in a sweep).
    extractor = features.extractor
    cache = features.cache
    built, t_features = features.claim_build()

    # 3. Support features: the plain cache, or, with rotation on, the rotated
    #    views of the support images only (train/good; extracted once, cached).
    t0 = time.perf_counter()
    views = None
    if rotation.applied:
        views = build_or_load_support_views(
            draw.samples, extractor, preprocess_cfg, angles=angles,
            cache_root=prepared.cache_root, dataset=reader.name, category=category,
            dtype=cache_dtype, provenance=provenance, device=device,
        )
        features.directories.add(views.directory)
        support = [v.features for v in views.views]
    else:
        support = [cache.get(s.relpath).features for s in draw.samples]
    t_support = time.perf_counter() - t0

    # 4. Detection.
    detector = PatchKNNDetector(detector_cfg, device=device)
    t0 = time.perf_counter()
    detector.fit(support)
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

    # 5. Metrics. Test labels are read here, for measurement only.
    metrics: dict[str, float | None] = {"image_auroc": _metric_or_none(image_auroc(labels, scores))}
    if pixel:
        m, a = prepare_pixel_metric_inputs(masks, maps, eval_cfg["pixel_metric_resolution"])
        metrics["pixel_auroc"] = _metric_or_none(pixel_auroc(m, a, n_bins=int(eval_cfg["pixel_auroc_bins"])))
        metrics["aupro"] = _metric_or_none(aupro(m, a, fpr_limit=float(eval_cfg["aupro_fpr_limit"])))
    undefined = sorted(key for key, v in metrics.items() if v is None)

    # 6. Latency of single-image inference from the image file: preprocess,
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
        "purpose": purpose,
        "dataset": reader.name,
        "category": category,
        "k": k,
        "seed": seed,
        "strategy": draw.strategy,
        "sweep": dict(sweep) if sweep is not None else None,
        "git_commit": provenance["git_commit"],
        "git_dirty": provenance["git_dirty"],
        "exploratory": provenance["exploratory"],
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "config": cfg,
        "data_config_sha256": sha256_file(prepared.data_cfg_path),
        "eval_config_sha256": sha256_file(prepared.eval_cfg_path),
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
            "dtype": cache.metadata["dtype"],
        },
        "settings": {
            "detector_convention": convention,
            "masking": masking.as_dict(),
            "rotation": {**rotation.as_dict(), "angles": angles if rotation.applied else None},
            "cache_dtype": cache_dtype,
        },
        "support_views": None if views is None else {
            "directory": str(views.directory),
            "fingerprint": views.fingerprint,
            "n_views_per_image": views.n_views_per_image,
            "images_built_this_run": views.images_built,
            "entry_commits": list(views.entry_commits),
        },
        "memory_bank_patches": int(detector.bank.shape[0]),
        "pixel_metric_resolution": eval_cfg["pixel_metric_resolution"] if pixel else None,
        "metrics": metrics,
        "undefined_metrics": undefined,
        "n_test": len(test),
        "n_anomalous": int(sum(labels)),
        "per_image": per_image,
        "timing_s": {
            "features": t_features, "support_views": t_support, "memory_bank": t_bank,
            "detection_all_test": t_detect,
            "total": time.perf_counter() - t_start,
        },
        "latency": latency,
        "memory": peak[0].as_dict(),
        "environment": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_cuda": torch.version.cuda,
            "torch": torch.__version__, "numpy": np.__version__,
            "python": sys.version.split()[0], "platform": platform.platform(),
        },
        "created_utc": utc_now_iso(),
    }
    if results_path.exists():
        raise ResultsExistError(f"{results_path} appeared during the run; not overwriting")
    _atomic_write_json(results_path, payload)
    return results_path


def run_fewshot(config_path: Path | str, *, exploratory: bool = False) -> Path:
    """Run the config and return the path of the results JSON written."""
    t_start = time.perf_counter()
    provenance = run_provenance(exploratory=exploratory)       # first: ADR-012
    config_path, cfg = load_config(config_path)
    prepared = prepare_run(cfg, config_path, exploratory=exploratory)
    if prepared.results_path.exists():
        raise ResultsExistError(f"{prepared.results_path} exists; results are never overwritten")
    return execute_run(prepared, FeatureContext(prepared, provenance), provenance, t_start=t_start)
