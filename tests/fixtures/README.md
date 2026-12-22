# Test fixtures

## `mvtec_reference.npz` / `mvtec_reference.json`

Reference values for the AUPRO and AUROC implementations in
[`src/fsad/eval/metrics.py`](../../src/fsad/eval/metrics.py), produced by
**MVTec's official MVTec AD evaluation code** run offline.

- `mvtec_reference.npz` — the inputs: small synthetic masks and anomaly maps,
  and the image-level label/score vectors. Nothing here is dataset imagery.
- `mvtec_reference.json` — the expected numbers, plus provenance: source URL,
  the official tarball's MD5, its licence, and the numpy/scipy versions used.

**The official code is not vendored here.** Its licence (BSD-3-Clause,
Copyright 2022 MVTec Software GmbH) would permit vendoring with the notice
retained — this is an engineering choice, not a licence constraint. Committing
only the generated numbers keeps a 2019-era code path and its `tifffile` and
`scipy.ndimage.measurements` dependencies out of the test suite, and leaves
nothing to keep in sync.

Note that the evaluation *code* licence is permissive and entirely separate from
the **CC BY-NC-SA 4.0** that covers the MVTec *data*. See
[docs/datasets.md §1.7](../../docs/datasets.md#17-metric-detail-from-the-official-scorer).

### Regenerating

```bash
curl -O https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_ad_evaluation.tar.xz
tar -xJf mvtec_ad_evaluation.tar.xz
python scripts/gen_metric_reference.py \
    --official-dir ./mvtec_ad_evaluation \
    --tarball ./mvtec_ad_evaluation.tar.xz
```

Every case is built from a fixed seed, so this reproduces byte-identical inputs
and the same expected values.

### What each case pins

| Case | What it is there to catch |
|---|---|
| `random_mixed_regions` | General agreement; regions of several sizes, one anomaly-free image, one single-pixel region, one border-touching region |
| `perfect` / `inverted` | The 1.0 and 0.0 endpoints |
| `tied_scores` | The tie-collapsing step, with only four distinct scores |
| `size_asymmetry` | Equal per-region weighting — also worked out by hand in `test_metrics.py` |
| `diagonal_connectivity` | 8-connectivity: a diagonal chain is one region, not six |
| `image_*` | Image-level AUROC, including an all-ties vector |

Agreement tolerance and its measured justification are documented at the top of
[`tests/test_metrics.py`](../test_metrics.py).

## `patchcore_reference.npz` / `patchcore_reference.json`

Reference outputs for [`src/fsad/features/patchcore.py`](../../src/fsad/features/patchcore.py),
produced by **the official PatchCore code** (amazon-science/patchcore-inspection,
commit `fcaa92f124fb1ad74a7acf56726decd4b27cbcad`, Apache-2.0), with
`PatchCore._embed` run unmodified.

- The npz holds fixed random layer2/layer3 feature maps and the official
  embedding of each. There are two cases: real WideResNet-50 channel counts with
  the published 1024/1024 setting, and odd non-square shapes with dimensions
  that don't divide evenly.
- The json records the source commit, licence, seed and torch/numpy versions.

Only the post-backbone aggregation is exercised. A stand-in backbone returns the
fixed tensors, so no weights are involved. The official modules import `faiss`
and `timm` at module level, but neither is used on this path, so the generator
registers empty stand-in modules for the import (faiss is excluded by ADR-001).
When this was written, our port matched the official output bitwise.

### Regenerating

```bash
git clone https://github.com/amazon-science/patchcore-inspection /path/to/pc
python scripts/gen_patchcore_reference.py --official-dir /path/to/pc
```
