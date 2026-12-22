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
