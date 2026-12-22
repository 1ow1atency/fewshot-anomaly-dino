# Sanity check: reproducing AnomalyDINO's MVTec AD few-shot results

**Status of the criterion: Approved by Ali Ekram, 2026-12-23.** It was proposed
by Claude on the same day and approved, with the pixel-metric addition and the
two-stage order below, in the review of PR #8. The rule for explained
deviations was added in the second review of PR #8, the same day. It was committed **before any
sanity run**. It does not change from here on. A changed criterion is a new
criterion, and the report says which one it used (below, "How the comparison is
made").

**Not a result of this project.** The sanity check tests whether our
implementation reproduces AnomalyDINO's published numbers in their own setting
(ADR-014, ADR-011 amendment). Its runs carry `purpose: sanity_check` and never
enter an experiment aggregate (`fsad.eval.aggregate`).

## Two stages: DEV first, held-out once

The held-out question raised when this was proposed is decided: **option 3, DEV
first** (Ali Ekram, 2026-12-23).
[research_plan.md](research_plan.md) §2.1 and §2.3 are amended to match.

**Stage A: DEV only, 672, per category.**

- **Sweep:** `sweeps/sanity_anomalydino_672_dev.yaml`.
- **Config:** `configs/fewshot/anomalydino_default_672.yaml`.
- **Grid:** the 8 DEV categories × k ∈ {1, 2, 4, 8, 16} × run indices 0–2
  (120 runs), with per-category cache clearing.
- **Reference:** each category is compared against the paper's Table 6.
- **Debugging:** if stage A fails, all debugging happens here, on DEV outputs
  only.

**Stage B: all 15 categories, 448, mean over categories.**

- **Sweep:** `sweeps/sanity_anomalydino_448.yaml`.
- **Config:** `configs/fewshot/anomalydino_default.yaml`.
- **Grid:** 15 categories × the same k and runs (225 runs).
- **Reference:** the mean over categories is compared against the paper's
  Table 2.
- **When:** it runs **once**, only after stage A has passed and the code has
  been tagged.
- **Held-out data:** it is the single scoring of the 7 HELD-OUT test sets that
  the research plan allows before configuration selection. It uses an
  externally fixed configuration, AnomalyDINO's, so it selects nothing.
- **After Stage B:** any code change made after seeing its results must be a
  documented bug fix, re-verified on DEV first (stage A again), and disclosed.

**The order is enforced, not only written down.** Stage B's sweep file lists
stage A's verdict in `requires_passed`. `scripts/run_sweep.py` refuses to start
it, even as a dry run, unless that verdict:

- is a PASS;
- was produced under this approved criterion;
- is not exploratory;
- is for the same code.

"The same code" means `src/`, `scripts/`, `configs/`, `pyproject.toml` and
`requirements.txt` have the same git objects at stage B's commit as at stage A's
results commit (`fsad.utils.provenance.code_fingerprint`). A change to any of
them after stage A means stage A runs again first.

## Published values (attributed; not ours)

All from Damm, Laszkiewicz, Lederer, Fischer, *AnomalyDINO: Boosting
Patch-based Few-shot Anomaly Detection with DINOv2*, arXiv:2405.14529v3
(13 Mar 2025). All values are in %, as mean ± standard deviation over three
runs. The runs use the first, second and third k training images (Section 4,
footnote 4, p. 6).

The values were transcribed from the paper's LaTeX source on arXiv:

- `tables/full_results_MVTec.tex` (Table 2);
- `tables/MVTec_per_object.tex` (Table 6).

Each was checked against arXiv's HTML rendering of v3. The source file also holds
an older per-category table, commented out and never published. It is not used.

### Stage B reference: Table 2 ("Anomaly detection on MVTec-AD"), p. 6

Rows "AnomalyDINO-S (448)". The columns used are:

- Classification AUROC (image AUROC);
- Segmentation AUROC (pixel AUROC);
- Segmentation PRO (AU-PRO).

| k | Image AUROC | Pixel AUROC | AU-PRO |
|---|---|---|---|
| 1 | 96.5 ± 0.4 | 96.3 ± 0.1 | 91.7 ± 0.1 |
| 2 | 96.7 ± 0.8 | 96.5 ± 0.2 | 92.0 ± 0.2 |
| 4 | 97.6 ± 0.1 | 96.7 ± 0.1 | 92.4 ± 0.1 |
| 8 | 98.0 ± 0.1 | 97.0 ± 0.1 | 92.7 ± 0.0 |
| 16 | 98.3 ± 0.1 | 97.1 ± 0.1 | 92.9 ± 0.1 |

Table 2 has no per-category values. At 448 the per-category results are
therefore reported as **NO REFERENCE**. Figure 11 (p. 17) shows 448, 1-shot, per
category, but as bars without printed values. Reading values off it would be an
estimate, which this project does not use.

### Stage A reference: Table 6 ("Detailed results on MVTec-AD"), p. 13

AnomalyDINO-S **(672)** with default preprocessing, per category.

**What Table 6 gives.** It gives mean ± std over three runs for every category
and every k ∈ {1, 2, 4, 8, 16}, for two metrics:

- image-level AUROC;
- PRO.

It gives **no pixel AUROC**, so pixel AUROC in stage A is **NO REFERENCE**. Its
"Mean" row averages all 15 categories, so it is not a reference for the 8 DEV
categories. Our DEV means are reported as **NO REFERENCE**.

Image AUROC, DEV categories:

| category | k=1 | k=2 | k=4 | k=8 | k=16 |
|---|---|---|---|---|---|
| bottle | 99.7 ± 0.2 | 99.9 ± 0.1 | 99.9 ± 0.1 | 100.0 ± 0.0 | 99.9 ± 0.1 |
| capsule | 90.2 ± 5.5 | 89.2 ± 7.9 | 95.8 ± 0.5 | 95.6 ± 0.5 | 95.5 ± 0.6 |
| carpet | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| leather | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| metal_nut | 99.9 ± 0.1 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| screw | 93.2 ± 0.3 | 93.5 ± 0.8 | 92.7 ± 2.3 | 93.5 ± 1.1 | 94.7 ± 0.9 |
| transistor | 90.9 ± 1.2 | 89.4 ± 4.6 | 93.2 ± 2.2 | 96.2 ± 1.3 | 97.6 ± 0.3 |
| wood | 98.0 ± 0.2 | 98.0 ± 0.1 | 97.9 ± 0.2 | 98.3 ± 0.4 | 98.3 ± 0.6 |

PRO, DEV categories:

| category | k=1 | k=2 | k=4 | k=8 | k=16 |
|---|---|---|---|---|---|
| bottle | 95.9 ± 0.3 | 96.3 ± 0.0 | 96.7 ± 0.1 | 96.5 ± 0.4 | 96.4 ± 0.4 |
| capsule | 97.1 ± 0.3 | 97.3 ± 0.6 | 97.9 ± 0.1 | 97.9 ± 0.1 | 98.1 ± 0.1 |
| carpet | 97.8 ± 0.0 | 97.9 ± 0.0 | 97.8 ± 0.0 | 97.8 ± 0.0 | 97.8 ± 0.0 |
| leather | 97.9 ± 0.1 | 97.8 ± 0.0 | 97.6 ± 0.1 | 97.6 ± 0.1 | 97.3 ± 0.2 |
| metal_nut | 94.2 ± 0.0 | 94.6 ± 0.2 | 95.3 ± 0.1 | 95.4 ± 0.3 | 95.7 ± 0.1 |
| screw | 93.4 ± 0.4 | 94.3 ± 0.4 | 94.5 ± 0.9 | 95.2 ± 0.5 | 95.9 ± 0.3 |
| transistor | 67.3 ± 2.1 | 68.4 ± 3.1 | 70.6 ± 1.4 | 75.3 ± 1.9 | 78.2 ± 1.4 |
| wood | 94.7 ± 0.1 | 94.6 ± 0.0 | 94.6 ± 0.1 | 94.4 ± 0.3 | 94.2 ± 0.4 |

These are the only numbers taken from the paper. They are AnomalyDINO's and are
never reported as ours (CLAUDE.md §1).

### Why the pixel metrics are the same setting as ours

The pixel metrics compare like with like for four reasons.

**What the paper says.** The paper names PRO only as "per-region overlap (PRO,
[2])" (Section 4). It does not state the FPR integration limit. Their evaluation
code at dd35b0f settles it, in `src/post_eval.py`:

- `eval_segmentation(..., pro_integration_limit=0.3)` at line 317;
- `eval_finished_run(..., pro_integration_limit = 0.3)` at line 451.

It integrates the PRO curve up to FPR 0.3 and divides by 0.3. That is our
`aupro` with `eval.aupro_fpr_limit: 0.3` (`configs/eval.yaml`).

**Resolution.** Their anomaly maps are resized to the test image's own size
(`dists2map(..., image_test.shape)`, `src/detection.py:193`), and compared with
the mask as read from disk (`post_eval.py:328-336`). That is native
ground-truth resolution, as in our ADR-010.

**Smoothing.** They apply Gaussian smoothing with σ = 4 at that resolution
(`src/utils.py:57`). Our `detector.smoothing_sigma: 4` is in native pixels.

**Pooling.** Pixel AUROC pools every pixel of every test image of a category,
normal images included with an all-zero mask (`post_eval.py:333-336, 354`). Ours
pools the same way (`fsad.pipeline`, step 5).

Two differences remain:

- **Our pixel AUROC is binned** at 65,536 bins. The measured error is below
  1e-7 (`fsad.eval.metrics.pixel_auroc`).
- **Image decoding:** they use OpenCV, we use PIL. For MVTec's PNGs the two
  decode identically.

Neither difference is near the tolerance.

## Criterion

**The rule, for every compared value.** Let μ_ref and σ_ref be the published
mean and standard deviation, and μ ours, in percent. The value **passes** if

  |μ − μ_ref| ≤ τ, with τ = max(2 · σ_ref, 0.5 points).

The test is two-sided: landing well *above* their number fails too, since it
would point to a different setting or a leak, not a better implementation.

**What "ours" is.**

- **Mean over categories, per k (stage B).**
  1. For each run r (0, 1, 2), take the mean over the stage's categories. This
     is the same aggregation as theirs.
  2. μ is the mean of those three run means.
- **Per category, per k (stage A).** μ is the mean of the three runs.

**What is compared.**

- **Stage A:**
  - per category, image AUROC (40 values) and AU-PRO (40 values), against
    Table 6;
  - pixel AUROC and every DEV mean are NO REFERENCE.
- **Stage B:**
  - per k, the 15-category mean of image AUROC, pixel AUROC and AU-PRO
    (15 values), against Table 2;
  - every per-category value is NO REFERENCE.

The tolerances that follow are:

- **Stage B:**
  - image AUROC: τ = 0.8, 1.6, 0.5, 0.5, 0.5 for k = 1, 2, 4, 8, 16;
  - pixel AUROC and AU-PRO: τ = 0.5 at every k (2σ ≤ 0.4 everywhere).
- **Stage A:** τ comes per cell from Table 6's σ. It ranges from the 0.5 floor
  up to 15.8 (capsule, image AUROC, k = 2).

**Outcome of a stage.** A stage **passes** only if:

- every compared value passes;
- the grid is complete: every result present (120 in stage A, 225 in stage B),
  with every compared metric defined.

A missing result, or an undefined value of a compared metric, makes the outcome
**INCOMPLETE**. It is never a pass. A NO REFERENCE value is reported and does
not enter the outcome.

### Why this rule

- **The differences we expect are small.** We use:
  - the same support images: their slices, on the archive whose MD5 matches the
    server's ETag;
  - the same weights;
  - the same scoring and pixel-metric conventions.

  What remains is:
  - the masking PCA solver, on 5 categories;
  - image decoding, identical for MVTec's PNGs;
  - GPU kernels and library versions.

  A correct port should land close. A large gap means a bug or a setting
  difference, which is what the check exists to catch.
- **Floor of 0.5 points = δ of ADR-006.** δ is the smallest image-AUROC
  difference this project treats as practically meaningful in its own
  comparisons.
  - A reproduction within δ cannot change any conclusion drawn at the precision
    we report.
  - A gap of δ or more is as large as the effects we want to resolve, so it
    counts as a failure to reproduce.
  - **Not 2σ alone.** Many published σ are 0.0 or 0.1. 2σ would then be at or
    below their 0.1-point rounding, and below what the environment differences
    above may plausibly produce.
- **The 2σ term widens the high-variance cells only.** These are k = 1, 2 in
  stage B, and cells such as capsule, screw and transistor at small k in
  stage A. With one or two support images, every run rests on very few reference
  images, so small feature differences move the per-run value more. Their own
  figures show this. Their README table (AnomalyDINO `README.md:96` at dd35b0f)
  reports the Table 2 means with σ = 0.5 and 1.0 at k = 1, 2, against 0.4 and
  0.8 in the paper. Re-runs with fixed support slices did not reproduce the
  per-run values exactly.
- **The same rule for pixel metrics.** This was decided in the review: pixel
  AUROC and AU-PRO are compared wherever the paper reports them for the same
  setting, by the same rule.
- **The verdict needs every value: a known cost.** Stage A compares 80 values,
  and one failure fails the stage. With the same support images, the
  differences should be systematic, not random. A single failing cell then
  points at something specific, and is investigated on DEV.
- **Wide tolerances are a weak test, and that is recorded.** Where Table 6's σ
  is large (capsule image AUROC at k = 1, 2: σ = 5.5 and 7.9), τ is wide. A pass
  there says little. The report shows the actual difference beside τ, so a
  reader can see how close each value came.
- **No rule on our standard deviation.** It is reported beside theirs. With the
  same support images it should be similar, but no threshold on it is
  pre-registered.

**If a stage fails.** The pipeline is investigated before anything later is
trusted (research plan §5.2), on DEV only. The criterion is not relaxed after
the fact.

## Explained deviations

This section was pre-registered on 2026-12-23, before any results existed
(Ali Ekram, second review of PR #8).

**A FAIL triggers investigation, never direct tuning.** A failing value may be
reclassified as **EXPLAINED DEVIATION** only through a **controlled
experiment**, and only if all of the following hold:

1. **It runs on DEV only.** Every result of the experiment is on a DEV category
   (`configs/splits/mvtec_dev_heldout.yaml`).
2. **It switches exactly one documented deviation** from ADR-014 to
   AnomalyDINO's behaviour. Its config differs from the stage's config, cell by
   cell, in exactly the override registered for that deviation below, and in
   nothing else. Its support images and data and eval configs are the stage's.
3. **It runs the same code as the stage.** The experiment's results commit and
   the stage's results commit have the same code fingerprint (`src/`,
   `scripts/`, `configs/`, `pyproject.toml`, `requirements.txt`). The switch
   is therefore the only difference.
4. **That alone brings the value within tolerance.** The value is recomputed
   from the experiment's results exactly as the stage computes it: the same
   runs, the same aggregation, the same tolerance. It must pass.

**What is recorded.** The experiment, its result and the reclassification are
recorded in the report. This includes the claims that do not hold, with the
reason.

**What stays FAIL.** A value that fails for any other reason stays FAIL. That
covers three cases:

- no registered deviation explains it;
- the experiment breaks a rule above;
- switching the deviation does not bring it within tolerance.

Only the deviations registered in the block below can explain a value.
Registering another one would be a criterion change, visible as such in every
report.

**The stage verdict.**

- **PASS WITH EXPLAINED DEVIATIONS.** If every non-passing value of a stage is
  explained this way, the verdict is PASS WITH EXPLAINED DEVIATIONS. That
  verdict also unlocks stage B. Stage B runs with our configuration unchanged:
  the deviation is kept, and it has been shown to account for the gap.
- **INCOMPLETE** stays INCOMPLETE. Only a FAIL can be explained.

**A consequence for stage B.** A stage B value is a mean over all 15 categories.
A DEV-only experiment cannot recompute it, so **a stage B FAIL cannot be
explained and stays FAIL.** The rule therefore applies in practice to stage A's
per-category values.

**The registered deviations.** These are the two ADR-014 differences from
AnomalyDINO's code that can move a sanity value. Each has a config switch,
which is off in every shipped config:

| Deviation | ADR-014 | Ours | AnomalyDINO's (the override) |
|---|---|---|---|
| `opencv_decoding` | "Remaining differences": decoding | PIL | `features.preprocess.decoder: opencv` |
| `randomized_pca` | item 8: deterministic PCA for masking | `svd_solver="full"` | `features.masking.pca_solver: randomized`, `pca_random_state: 0` |

AnomalyDINO's randomized PCA is unseeded. The experiment fixes the seed at 0, so
it can be re-run identically (CLAUDE.md §3), and it is one draw of their
algorithm. The other ADR-014 items do not apply to the sanity setting:

- patch-grid fitting is identical for MVTec at 448 and 672;
- the sanity configs already use float32, as AnomalyDINO does;
- the short-slice rule never arises on this grid.

**How to claim an explanation.**

1. **Write a sweep for the controlled experiment.** Its base config is the
   stage's config. Its categories must be DEV only, and must include the failing
   value's category. It has the stage's k values and runs. It applies the one
   registered override, as its sweep-wide `overrides`. Put it in
   `sweeps/experiments/`.
2. **Run it at the stage's code.** Bring its results back like any sweep.
3. **List the claim** in `sweeps/explanations/<stage sweep name>.yaml`:

   ```yaml
   explanations_version: 1
   stage: stage_a
   explanations:
     - metric: image_auroc
       category: screw          # null only for a mean-level value
       k: 4
       deviation: randomized_pca
       experiment_sweep: sweeps/experiments/<name>.yaml
       investigation: >-
         What was examined, and why this deviation was suspected.
   ```

4. **Run the comparison** with `--explanations` on that file.

The file holds references only. Every number is read from results files.

## How the comparison is made

`scripts/compare_sanity.py --sweep <sweep file>` reads the block below; nothing
in the code repeats these values. It picks the stage whose `sweep` is the sweep
file's name. Then it:

1. reads every results file of the sweep. It refuses any whose purpose is not
   `sanity_check`, or whose setting differs from the stage's `setting`.
2. aggregates through `fsad.eval.aggregate`: provenance and purpose rules, and
   `nan` never averaged away.
3. writes `results/reports/<sweep name>.md`. The report gives, for each metric,
   PASS / FAIL / EXPLAINED DEVIATION / INCOMPLETE / NO REFERENCE per k and per
   category, and the stage's outcome. With `--explanations`, it also checks every
   claim and lists each one, its controlled experiment and its result.
4. writes the machine-readable verdict `results/reports/<sweep name>.json`. It
   holds the outcome, the criterion's status and SHA-256, the results commit and
   the code fingerprint at that commit. Stage B's sweep requires this file.

The report also records:

- the SHA-256 of this file;
- whether the criterion block at the results' git commit equals the one used;
- the criterion's status at that commit;
- for stage B, whether stage A's verdict is a PASS for the same code.

A criterion changed or approved only after the runs is therefore visible as
such.

<!-- sanity-criterion:begin -->
```yaml
criterion_version: 2
status: Approved          # Proposed | Approved
approved_by: Ali Ekram
approved_on: 2026-12-23
metrics: [image_auroc, pixel_auroc, aupro]   # results fields; compared in percent (x 100)
tolerance:
  std_multiplier: 2.0
  floor_points: 0.5
stages:
  stage_a:
    sweep: sanity_anomalydino_672_dev
    requires_pass: null
    setting:                  # every results file must match this
      purpose: sanity_check
      dataset: mvtec_ad
      backbone: dinov2_vits14
      resolution: 672
      support_strategy: anomalydino_slice
      rotation: agnostic
      masking: anomalydino_table
    grid:
      categories: [bottle, capsule, carpet, leather, metal_nut, screw, transistor, wood]   # DEV
      k: [1, 2, 4, 8, 16]
      runs: [0, 1, 2]
    reference:
      source: >-
        Damm et al., AnomalyDINO, arXiv:2405.14529v3, Table 6, p. 13,
        AnomalyDINO-S (672), columns AUROC (image) and PRO (%)
      mean_over_categories: {}      # Table 6's Mean row covers all 15 categories
      per_category:                 # no pixel AUROC in Table 6
        image_auroc:
          bottle: {1: {mean: 99.7, std: 0.2}, 2: {mean: 99.9, std: 0.1}, 4: {mean: 99.9, std: 0.1}, 8: {mean: 100.0, std: 0.0}, 16: {mean: 99.9, std: 0.1}}
          capsule: {1: {mean: 90.2, std: 5.5}, 2: {mean: 89.2, std: 7.9}, 4: {mean: 95.8, std: 0.5}, 8: {mean: 95.6, std: 0.5}, 16: {mean: 95.5, std: 0.6}}
          carpet: {1: {mean: 100.0, std: 0.0}, 2: {mean: 100.0, std: 0.0}, 4: {mean: 100.0, std: 0.0}, 8: {mean: 100.0, std: 0.0}, 16: {mean: 100.0, std: 0.0}}
          leather: {1: {mean: 100.0, std: 0.0}, 2: {mean: 100.0, std: 0.0}, 4: {mean: 100.0, std: 0.0}, 8: {mean: 100.0, std: 0.0}, 16: {mean: 100.0, std: 0.0}}
          metal_nut: {1: {mean: 99.9, std: 0.1}, 2: {mean: 100.0, std: 0.0}, 4: {mean: 100.0, std: 0.0}, 8: {mean: 100.0, std: 0.0}, 16: {mean: 100.0, std: 0.0}}
          screw: {1: {mean: 93.2, std: 0.3}, 2: {mean: 93.5, std: 0.8}, 4: {mean: 92.7, std: 2.3}, 8: {mean: 93.5, std: 1.1}, 16: {mean: 94.7, std: 0.9}}
          transistor: {1: {mean: 90.9, std: 1.2}, 2: {mean: 89.4, std: 4.6}, 4: {mean: 93.2, std: 2.2}, 8: {mean: 96.2, std: 1.3}, 16: {mean: 97.6, std: 0.3}}
          wood: {1: {mean: 98.0, std: 0.2}, 2: {mean: 98.0, std: 0.1}, 4: {mean: 97.9, std: 0.2}, 8: {mean: 98.3, std: 0.4}, 16: {mean: 98.3, std: 0.6}}
        aupro:
          bottle: {1: {mean: 95.9, std: 0.3}, 2: {mean: 96.3, std: 0.0}, 4: {mean: 96.7, std: 0.1}, 8: {mean: 96.5, std: 0.4}, 16: {mean: 96.4, std: 0.4}}
          capsule: {1: {mean: 97.1, std: 0.3}, 2: {mean: 97.3, std: 0.6}, 4: {mean: 97.9, std: 0.1}, 8: {mean: 97.9, std: 0.1}, 16: {mean: 98.1, std: 0.1}}
          carpet: {1: {mean: 97.8, std: 0.0}, 2: {mean: 97.9, std: 0.0}, 4: {mean: 97.8, std: 0.0}, 8: {mean: 97.8, std: 0.0}, 16: {mean: 97.8, std: 0.0}}
          leather: {1: {mean: 97.9, std: 0.1}, 2: {mean: 97.8, std: 0.0}, 4: {mean: 97.6, std: 0.1}, 8: {mean: 97.6, std: 0.1}, 16: {mean: 97.3, std: 0.2}}
          metal_nut: {1: {mean: 94.2, std: 0.0}, 2: {mean: 94.6, std: 0.2}, 4: {mean: 95.3, std: 0.1}, 8: {mean: 95.4, std: 0.3}, 16: {mean: 95.7, std: 0.1}}
          screw: {1: {mean: 93.4, std: 0.4}, 2: {mean: 94.3, std: 0.4}, 4: {mean: 94.5, std: 0.9}, 8: {mean: 95.2, std: 0.5}, 16: {mean: 95.9, std: 0.3}}
          transistor: {1: {mean: 67.3, std: 2.1}, 2: {mean: 68.4, std: 3.1}, 4: {mean: 70.6, std: 1.4}, 8: {mean: 75.3, std: 1.9}, 16: {mean: 78.2, std: 1.4}}
          wood: {1: {mean: 94.7, std: 0.1}, 2: {mean: 94.6, std: 0.0}, 4: {mean: 94.6, std: 0.1}, 8: {mean: 94.4, std: 0.3}, 16: {mean: 94.2, std: 0.4}}
  stage_b:
    sweep: sanity_anomalydino_448
    requires_pass: stage_a
    setting:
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
        rows "AnomalyDINO-S (448)", columns Classification AUROC,
        Segmentation AUROC and Segmentation PRO (%)
      mean_over_categories:
        image_auroc:
          1: {mean: 96.5, std: 0.4}
          2: {mean: 96.7, std: 0.8}
          4: {mean: 97.6, std: 0.1}
          8: {mean: 98.0, std: 0.1}
          16: {mean: 98.3, std: 0.1}
        pixel_auroc:
          1: {mean: 96.3, std: 0.1}
          2: {mean: 96.5, std: 0.2}
          4: {mean: 96.7, std: 0.1}
          8: {mean: 97.0, std: 0.1}
          16: {mean: 97.1, std: 0.1}
        aupro:
          1: {mean: 91.7, std: 0.1}
          2: {mean: 92.0, std: 0.2}
          4: {mean: 92.4, std: 0.1}
          8: {mean: 92.7, std: 0.0}
          16: {mean: 92.9, std: 0.1}
      per_category: {}          # none published at 448
explained_deviations:           # see "Explained deviations" above
  experiment_scope: mvtec_dev   # controlled experiments run on DEV categories only
  deviations:
    opencv_decoding:
      adr: >-
        ADR-014, "Remaining differences": decoding (PIL here, OpenCV in AnomalyDINO)
      override:
        features.preprocess.decoder: opencv
    randomized_pca:
      adr: >-
        ADR-014 item 8: deterministic PCA for masking (full here, randomized in AnomalyDINO)
      override:
        features.masking.pca_solver: randomized
        features.masking.pca_random_state: 0
```
<!-- sanity-criterion:end -->
