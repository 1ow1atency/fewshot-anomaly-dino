# Precision check: float16 against float32 feature cache

Sweep `precision_check`, results at commit `7f543337522adab95b13b615717b3348203ecf94`, 30 runs = 15 pairs (float32 and float16 on the same category, k, seed and supports). Differences are **float16 − float32**, on the 0–1 scale of the metrics.

## Criterion

**None was pre-registered.** ADR-014 (item 9) planned this check and said what to record: the difference in per-image scores and in the metrics. It set no threshold. So this report states the differences and does not call float16 acceptable or not. That decision is the author's, and no threshold is derived here after the fact.

## Maximum absolute differences over all pairs

| Quantity | max abs difference | at | undefined pairs |
|---|---:|---|---:|
| image AUROC | 0.000204960 | k=4, seed=1000 | 0 |
| pixel AUROC | 0.000000798 | k=2, seed=1001 | 0 |
| AUPRO | 0.000003544 | k=8, seed=1001 | 0 |
| per-image anomaly score | 0.000027342 | k=2, seed=1001 | 0 |

## Per pair

| k | seed | image AUROC float32 | Δ image AUROC | pixel AUROC float32 | Δ pixel AUROC | AUPRO float32 | Δ AUPRO | max abs Δ score | mean abs Δ score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1000 | 0.678213 | +0.00e+00 | 0.953825 | -6.59e-07 | 0.830617 | -2.42e-06 | 2.009e-05 | 3.809e-06 |
| 1 | 1001 | 0.656487 | +0.00e+00 | 0.944314 | -5.89e-07 | 0.814378 | -1.24e-06 | 2.555e-05 | 4.418e-06 |
| 1 | 1002 | 0.650748 | +0.00e+00 | 0.952828 | -1.71e-07 | 0.836272 | +1.10e-07 | 1.472e-05 | 3.924e-06 |
| 2 | 1000 | 0.722074 | +0.00e+00 | 0.961416 | -3.46e-07 | 0.863444 | -1.98e-06 | 2.009e-05 | 3.584e-06 |
| 2 | 1001 | 0.626153 | +0.00e+00 | 0.943537 | -7.98e-07 | 0.811444 | -2.01e-06 | 2.734e-05 | 4.816e-06 |
| 2 | 1002 | 0.665095 | +0.00e+00 | 0.955520 | -3.28e-07 | 0.841657 | -8.47e-07 | 1.620e-05 | 3.909e-06 |
| 4 | 1000 | 0.699529 | +2.05e-04 | 0.963415 | +3.99e-08 | 0.876631 | -6.22e-07 | 1.179e-05 | 3.634e-06 |
| 4 | 1001 | 0.816151 | +0.00e+00 | 0.971682 | +6.78e-08 | 0.888816 | +1.66e-07 | 1.210e-05 | 3.193e-06 |
| 4 | 1002 | 0.823119 | +0.00e+00 | 0.973915 | -2.88e-07 | 0.891886 | -1.37e-06 | 1.620e-05 | 3.194e-06 |
| 8 | 1000 | 0.767370 | +0.00e+00 | 0.972417 | +4.19e-07 | 0.903358 | +2.06e-06 | 8.735e-06 | 3.185e-06 |
| 8 | 1001 | 0.841566 | +0.00e+00 | 0.975665 | +5.68e-07 | 0.885943 | +3.54e-06 | 1.295e-05 | 3.023e-06 |
| 8 | 1002 | 0.877229 | +0.00e+00 | 0.977563 | +4.28e-07 | 0.911852 | +1.24e-06 | 1.483e-05 | 3.051e-06 |
| 16 | 1000 | 0.940767 | +0.00e+00 | 0.987807 | +3.30e-07 | 0.948395 | +1.95e-06 | 8.348e-06 | 2.395e-06 |
| 16 | 1001 | 0.884812 | +0.00e+00 | 0.985068 | +3.80e-07 | 0.926445 | +2.89e-06 | 1.218e-05 | 2.848e-06 |
| 16 | 1002 | 0.905104 | +0.00e+00 | 0.985228 | +4.80e-07 | 0.934885 | +1.55e-06 | 1.887e-05 | 2.883e-06 |

Full-precision values for both variants are in the `.json` file beside this report.

## Run times (from the progress log)

- Sweep, `sweep_start` to `sweep_end`: 2121.0 s.
- All 30 runs: min 63.0 s, median 64.4 s, max 156.9 s.
- The 28 runs that did not build a feature cache: min 63.0 s, median 64.3 s, max 67.9 s.
- float16 k=1 seed=1000 built the float16 cache: 145.0 s in total, of which feature extraction 81.0 s.
- float32 k=1 seed=1000 built the float32 cache: 156.9 s in total, of which feature extraction 87.0 s.

## Environment (from the environment record)

- Recorded 2026-12-31T21:57:27+00:00, tag `run-precision-2027-01-01`, commit `7f543337522adab95b13b615717b3348203ecf94`.
- GPUs: Tesla T4 (15.64 GB, capability 7.5), Tesla T4 (15.64 GB, capability 7.5).
- Python 3.13.16, Linux-6.18.67+-x86_64-with-glibc2.39; torch 2.11.0+cu130, CUDA build 13.0, cuDNN 92700.
- Packages: matplotlib 3.10.0, mlflow 3.19.0, numpy 2.1.3, opencv-python-headless 4.14.0.94, packaging 26.3, pillow 13.0.0, pyyaml 6.0.3, scikit-learn 1.6.1, scipy 1.16.3, torch 2.11.0+cu130, torchvision 0.26.0+cu130, tqdm 4.67.3.

## Data staging (from the data-staging record)

- Source: **archive** (1 archive(s), 0 extracted tree(s) found). Archive size and MD5 check: True. Full integrity check: True (image headers inspected: True).
- 2026-12-31T21:57:30+00:00 to 2026-12-31T21:59:00+00:00: 90 s (the record's timestamps have one-second resolution).
- Unpacked: 6644 files, 5271247124 bytes.
- Free space at `/tmp` before extraction: 2683662770176 bytes (required: 5822218240).
- **Redacted record:** paths in archive_check.root, found.archives[0], source_path had the Kaggle account and private dataset name replaced by `/kaggle/input/datasets/<kaggle-user>/<dataset>`; no other value was changed, and only this note was added.

## Provenance

- Inputs: 33 files (the results under `results/sweeps/precision_check/results`, the progress log and the environment and data-staging records), listed with SHA-256 in the `.json`.
- Written by `scripts/compare_precision.py` at commit 6bed05ac11521a3069cb1492363095940f449618 (dirty: False, exploratory: False).
