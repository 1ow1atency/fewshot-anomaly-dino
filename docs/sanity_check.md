# Sanity check: reproducing AnomalyDINO's MVTec AD few-shot table

**Status of the criterion: Proposed** (drafted by Claude, 2026-12-23; awaiting
Ali Ekram's approval). It is written, and committed, **before any sanity run**.
Once approved it does not change. A changed criterion is a new criterion, and
the report says which one it used (below, "How the comparison is made").

**Not a result of this project.** The sanity check tests whether our
implementation reproduces AnomalyDINO's published numbers in their own setting
(ADR-014, ADR-011 amendment). Its runs carry `purpose: sanity_check` and never
enter an experiment aggregate (`fsad.eval.aggregate`).

## Decision needed before the sweep runs: the held-out categories

`sweeps/sanity_anomalydino_448.yaml` covers all 15 MVTec AD categories,
because the published figures are means over all 15. That includes the 7
HELD-OUT categories. Research plan §2.1 and §2.3 say their test sets are
"scored once, with the DEV-chosen config" (stage 4b). The sanity sweep would
score them earlier, with AnomalyDINO's configuration.

- **Is it selection?** Measuring a fixed external configuration selects
  nothing.
- **Where the leak would be.** If the check fails and the code is then changed
  until it passes, held-out test results will have shaped the pipeline.

The options, for Ali to choose:

1. **Run all 15 (as specified), and amend §2.3.** Record that the held-out test
   sets are also scored once in the sanity check. Fix now the rule for a
   failure: debugging may use only the DEV categories' outputs. Any fix is
   recorded with what triggered it.
2. **DEV only.** Run the 8 DEV categories. No published mean covers exactly
   those 8, and the paper has no per-category values at 448 (see below).
   Compare per category at 672 against the paper's Table 6
   (`configs/fewshot/anomalydino_default_672.yaml`). With per-category cache
   clearing, the disk need is one category at a time.
3. **Both, in order.** Run option 2 first. Run all 15 only after the DEV
   comparison passes, so a failure is never debugged on held-out results.

Until this is decided, the sanity sweep should not be run.

## Published values (attributed; not ours)

From Damm, Laszkiewicz, Lederer, Fischer, *AnomalyDINO: Boosting Patch-based
Few-shot Anomaly Detection with DINOv2*, arXiv:2405.14529v3 (13 Mar 2025),
**Table 2 ("Anomaly detection on MVTec-AD"), p. 6**. Rows
"AnomalyDINO-S (448)", column Classification AUROC. Image-level AUROC in %,
mean ± standard deviation over three runs. The runs use the first, second and
third k training images (Section 4, footnote 4, p. 6).

| k | AUROC (%) |
|---|---|
| 1 | 96.5 ± 0.4 |
| 2 | 96.7 ± 0.8 |
| 4 | 97.6 ± 0.1 |
| 8 | 98.0 ± 0.1 |
| 16 | 98.3 ± 0.1 |

These are the only numbers taken from the paper. They are AnomalyDINO's and
are never reported as ours (CLAUDE.md §1).

**No per-category reference exists at 448.**

- Table 6 (p. 13) gives per-category image AUROC for AnomalyDINO-S **(672)**
  only.
- Figure 11 (p. 17) shows 448, 1-shot, per category, but as bars without
  printed values. Reading values off it would be an estimate, which this
  project does not use.

So at 448 the per-category results are reported without a verdict.

## Proposed criterion

**Per k.** Let μ_ref(k) and σ_ref(k) be the table's mean and standard deviation.

1. For each of our runs r (0, 1, 2), let m_r(k) be the mean image AUROC over
   the 15 categories, in percent. This is the same aggregation as theirs.
2. Let μ(k) be the mean of the three m_r(k).
3. The check **passes at k** if

   |μ(k) − μ_ref(k)| ≤ τ(k), with τ(k) = max(2 · σ_ref(k), 0.5 points).

   That gives τ = 0.8, 1.6, 0.5, 0.5, 0.5 for k = 1, 2, 4, 8, 16. The test is
   two-sided: landing well *above* their numbers fails too, since it would
   point to a different setting or a leak, not a better implementation.

**Overall.** The sanity check **passes** only if:

- every k passes;
- the grid is complete: 15 categories × 5 k × 3 runs = 225 results, each with
  a defined image AUROC.

A missing or undefined result makes the outcome **INCOMPLETE**. It is never a
pass.

**Per category.** Our mean ± standard deviation over the three runs is reported
for every category and k. The status is **NO REFERENCE** at 448. If per-category
reference values are added to the criterion (for example Table 6, for a 672
sweep), the same rule applies per category.

### Why this rule

- **The differences we expect are small.** We use the same support images
  (their slices, on the archive whose MD5 matches the server's ETag), the same
  weights and the same scoring conventions. What remains is:
  - the masking PCA solver, on 5 categories;
  - image decoding, identical for MVTec's PNGs;
  - GPU kernels and library versions.

  A correct port should land close. A large gap means a bug or a setting
  difference, which is what the check exists to catch.
- **Floor of 0.5 points = δ of ADR-006.** δ is the smallest image-AUROC
  difference this project treats as practically meaningful in its own
  comparisons. A reproduction within δ cannot change any conclusion drawn at
  the precision we report. A gap of δ or more is as large as the effects we
  want to resolve, so it counts as a failure to reproduce.
  - **Not 2σ alone.** At k ≥ 4 their σ is 0.1, so 2σ would be 0.2. That is
    barely above their 0.1-point rounding, and below what the environment
    differences above may plausibly produce.
  - **Why 0.5 and not 1.0.** The 1.0 floor in Ali's example would accept gaps
    twice as large as δ.
- **The 2σ term widens k = 1, 2 only.** With one or two support images, every
  run rests on very few reference images, so small feature differences move
  the per-run AUROC more. Their own figures show this:
  - Their README table (AnomalyDINO `README.md:96` at dd35b0f) reports the
    same means with σ = 0.5 and 1.0 at k = 1, 2, against 0.4 and 0.8 in the
    paper. Re-runs with fixed support slices did not reproduce the per-run
    values exactly.
  - At k ≥ 4 the two sources agree.
- **No rule on our standard deviation.** It is reported beside theirs. With the
  same support images it should be similar, but no threshold on it is
  pre-registered.

**If it fails.** The pipeline is investigated before stage 1 is trusted
(research plan §5.2). The criterion is not relaxed after the fact.

## How the comparison is made

`scripts/compare_sanity.py` reads the block below; nothing in the code repeats
these values. It:

1. reads every results file of the sweep, and refuses any whose purpose is not
   `sanity_check`, or whose setting differs from the `setting` block;
2. aggregates through `fsad.eval.aggregate`: provenance and purpose rules, and
   `nan` never averaged away;
3. writes a markdown report to `results/reports/` with PASS / FAIL /
   INCOMPLETE per k and overall, and the per-category table.

The report also records:

- the SHA-256 of this file;
- whether the criterion block at the results' git commit equals the one used;
- the criterion's status at that commit (`Proposed` or `Approved`).

A criterion approved only after the runs is therefore visible as such.

On approval, set `status: Approved`, `approved_by` and `approved_on` in the
block, and the status line at the top, in the same commit.

<!-- sanity-criterion:begin -->
```yaml
criterion_version: 1
status: Proposed          # Proposed | Approved
approved_by: null
approved_on: null
metric: image_auroc       # results field; compared in percent (x 100)
setting:                  # every results file must match this
  purpose: sanity_check
  dataset: mvtec_ad
  backbone: dinov2_vits14
  resolution: 448
  support_strategy: anomalydino_slice
  rotation: agnostic
  masking: anomalydino_table
grid:
  categories: [bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill,
               screw, tile, toothbrush, transistor, wood, zipper]
  k: [1, 2, 4, 8, 16]
  runs: [0, 1, 2]
reference:
  source: >-
    Damm et al., AnomalyDINO, arXiv:2405.14529v3, Table 2, p. 6,
    rows "AnomalyDINO-S (448)", column Classification AUROC (%)
  mean_over_categories:
    1: {mean: 96.5, std: 0.4}
    2: {mean: 96.7, std: 0.8}
    4: {mean: 97.6, std: 0.1}
    8: {mean: 98.0, std: 0.1}
    16: {mean: 98.3, std: 0.1}
  per_category: {}        # none published at 448
tolerance:
  std_multiplier: 2.0
  floor_points: 0.5
```
<!-- sanity-criterion:end -->
