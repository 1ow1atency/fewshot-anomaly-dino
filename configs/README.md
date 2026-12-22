# Configs

One YAML file per experiment. A config is the single source of truth for a run:
dataset, backbone, few-shot shot count, scorer, random seed, and output paths.

Every number reported anywhere in this repository must be traceable to a config
in this directory, together with the seed and git commit recorded in the
corresponding results file.

## Layout

- `data.yaml`: dataset locations under `DATA_ROOT`, the VisA split file and
  its hash, the reference preprocessing, and seeds and manifest location.
- `eval.yaml`: pixel-metric resolution (ADR-010), AUPRO limit, histogram bins,
  latency profiling.
- `splits/mvtec_dev_heldout.yaml`: the pre-registered category split.
  Do not edit.
- `fewshot/*.yaml`: one run cell each, for `scripts/run_fewshot.py`. The
  `run` block names dataset, category, k and seed. Every other block sets the
  backbone, preprocessing, masking and detector conventions, each cited with
  file:line in the module that implements it (ADR-014).
  Each file declares a `purpose`, which is recorded in its results file. Only
  `experiment` runs are cells of the research plan.
  - `dinov2_vits14_448.yaml` (`experiment`): the research plan's reference
    configuration.
  - `dinov2_vitb14_448.yaml` (`experiment`): the ViT-B/14 backbone point.
  - `wrn50_256.yaml` (`experiment`): WideResNet-50 with PatchCore's features,
    through the same detector as DINOv2 (RQ1c).
  - `wrn50_256_patchcore_baseline.yaml` (`baseline`): the same features with
    PatchCore's own scoring.
  - `anomalydino_default.yaml` (`sanity_check`): AnomalyDINO's default
    setting, to compare against their published MVTec AD numbers.
  - `dinov2_vits14_448_float32.yaml` (`precision_check`): the reference with
    a float32 feature cache, to measure the cost of float16 (ADR-014).
