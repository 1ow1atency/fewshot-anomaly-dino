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
  - `dinov2_vits14_448.yaml`: the research plan's reference configuration.
  - `dinov2_vitb14_448.yaml`: the ViT-B/14 backbone point.
  - `wrn50_256.yaml`: WideResNet-50 with PatchCore's features and scoring.
