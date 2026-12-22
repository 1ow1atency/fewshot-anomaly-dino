# Research plan — support-set choice and configuration in few-shot AD

> **Status: approved by project author (Ali Ekram), 2026-12-22.**
> This is a self-directed project; the author is the decision-maker. Approval
> covers the design, not the outcome: no pipeline code has been written and no
> experiment has been run. Every number below is an *estimate* or a *target*,
> never a result. Results, when they exist, live in `results/` with a config, a
> seed and a commit hash, per rule 1 of [CLAUDE.md](../CLAUDE.md).

> **Amended 2026-12-22** (author's review of PR #6, ADR-014): "masking on"
> means AnomalyDINO's per-category masking table; support **rotation
> augmentation** is added as a configuration factor (stage 4c) with hypothesis
> H1d; the backbone comparison uses one shared detector, with the
> PatchCore-faithful scorer kept as a separately labelled baseline.

> **Amended 2026-12-23** (author's review of PR #8): the AnomalyDINO sanity
> check runs in two stages ([docs/sanity_check.md](sanity_check.md)). Stage A
> runs on DEV only. Stage B scores the HELD-OUT test sets once, with an
> externally fixed configuration, before any configuration selection
> (§2.1, §2.3, §5).

**Target completion: 2027-03-30** (placeholder, may change).
Author: Ali Ekram. Drafted 2026-12-22.
Companion to [literature_review.md](literature_review.md); the novelty claims
here must stay consistent with it.

---

## 0. Central question

> **How much of reported few-shot anomaly detection performance comes from
> support-set choice and configuration rather than from the method, and do
> configurations chosen on MVTec AD transfer unchanged to VisA?**

This merges RQ1 (sensitivity) and RQ3 (cross-domain transfer) from candidate A
into candidate B's framing, as agreed. The study is a **measurement**, not a new
method. See [§8](#8-what-is-novel-and-what-is-not).

---

## 1. Research questions and hypotheses

Each hypothesis states in advance what would support it and what would reject it,
so the result cannot be reinterpreted after the fact.

### RQ1 — Sensitivity to support-set draw

*Over many random support draws from `train/good`, what is the distribution of
performance at k ∈ {1, 2, 4, 8}, and how does it compare between a ViT
(DINOv2) and a CNN (WideResNet-50) backbone?*

- **H1a.** Support-draw spread is largest at k = 1 and shrinks monotonically with
  k.
  - *Supported if:* median IQR of image AUROC across categories decreases
    monotonically over k ∈ {1,2,4,8}.
  - *Rejected if:* IQR is flat in k, or non-monotonic beyond noise.
  - *Prior:* AnomalyDINO App. B.2 (p. 14) asserts this qualitatively; we are
    quantifying it, not discovering it.
- **H1b.** At k ≤ 2, the best-minus-worst spread over draws **exceeds the
  margins separating published methods**.
  - *Supported if:* median best−worst image-AUROC gap at k=1 exceeds 3.5 points
    (the WinCLIP+ → AnomalyDINO-S 1-shot gap in AnomalyDINO Tab. 2).
  - *Partially supported if:* it exceeds 0.1 points (the AnomalyDINO-S 448 vs
    672 gap at 4 shots) but not 3.5 — this already implies resolution
    comparisons at that granularity are unsupported by 3 runs.
  - *Rejected if:* the gap is below 0.1 points, i.e. support choice is
    immaterial.
- **H1c.** DINOv2 features are **less** sensitive to support choice than
  WideResNet-50 features.
  - *Supported if:* paired per-category IQR is smaller for DINOv2 at matched k,
    with a 95% bootstrap CI on the difference excluding 0.
  - *Rejected if:* CI contains 0 or favours the CNN.
  - *Note:* this is the one place where a null result is awkward to interpret —
    equal sensitivity would still be reportable, but weakly.
  - *Scoring:* both backbones go through the **same** detector (cosine
    distance, k = 1, mean of the top 1%, σ = 4), so only the features differ
    (ADR-014). A PatchCore-faithful WideResNet scorer (squared L2, maximum)
    is run as a separately labelled baseline and is not part of this test.
- **H1d.** Rotation augmentation of the support set (AnomalyDINO's default:
  every support image also enters the memory bank rotated by 45°, 90°, …, 315°)
  **may reduce** support-draw sensitivity. A tiny bank covers few orientations,
  and a draw whose orientation differs from much of the test set is penalised;
  rotated views widen that coverage.
  - *Supported if:* at k ∈ {1, 2}, paired per-category IQR of image AUROC is
    smaller with augmentation on than off, at matched draws (common random
    numbers), with a 95% bootstrap CI on the difference excluding 0.
  - *Rejected if:* the CI contains 0 or favours augmentation off.
  - *Expected pattern, stated in advance:* the effect, if any, is largest on
    categories whose training images vary in orientation (AnomalyDINO's
    "informed" setting rotates only hazelnut and screw). Rotation could also
    hide orientation defects (for example MVTec's metal_nut *flip* and
    transistor *misplaced*), so augmentation's effect on the **mean** is
    reported per category and may be negative where its effect on the spread
    is positive.

### RQ2 — Selection strategy

*Under one identical patch-kNN pipeline, with only the selection rule varying:
random, K-means medoids, greedy coreset.*

- **H2a.** Diversity-aware selection reduces **variance** relative to random.
  - *Supported if:* paired per-category IQR shrinks, CI excludes 0.
  - *Prior:* SubtleDC (CVPRW 2026) already reports this for CNN backbones under
    quantization. A confirmation on DINOv2 is a replication, and must be
    labelled as one.
- **H2b.** Diversity-aware selection improves the **mean** by a *small* amount.
  - *Supported if:* mean paired gain is positive, CI excludes 0, **and** exceeds
    the practical threshold δ = 0.5 image-AUROC points
    ([§4](#4-statistical-analysis-plan)).
  - *Rejected if:* CI contains 0, or the gain is below δ.
  - *Prior expectation:* **rejection on the mean is the likely outcome.**
    Geometry over Density reports ≈ +1.0 AUROC for Facility Location over random
    in a related task; SubtleDC's gain is mainly in variance. We are
    pre-committing to this expectation so that a small gain is not written up as
    a success.
- **H2c.** The ranking of strategies is consistent across categories.
  - *Supported if:* the best strategy wins in a clear majority of categories.
  - *Rejected if:* per-category winners are effectively arbitrary — which would
    itself be a finding about selection advice.

### RQ3 — Transfer of configuration from MVTec AD to VisA

*Configuration and strategy chosen on MVTec AD, then applied **frozen** to VisA.*

- **H3a.** The strategy that wins on MVTec AD also wins on VisA.
  - *Supported if:* same winner, and its VisA gain over random has a CI
    excluding 0.
  - *Rejected if:* the winner changes, or its VisA gain vanishes.
- **H3b.** The performance cost of transferring a frozen configuration, rather
  than tuning on VisA, is small relative to support-draw spread.
  - *Supported if:* (best VisA config − frozen MVTec-chosen config) < median
    support IQR on VisA.
  - *Rejected if:* it is larger, i.e. per-dataset tuning matters more than
    support choice.
  - **Caveat, stated now:** measuring "best VisA config" requires sweeping
    configurations on VisA, which consumes VisA's status as an untouched test
    set. H3b is therefore a **post-hoc, disclosed** analysis run *after* the
    frozen H3a evaluation is recorded and committed. It is reported separately
    and never folded into the headline transfer claim.
- **H3c.** The configuration chosen on the MVTec DEV categories holds up on the
  MVTec HELD-OUT categories ([§2.3](#23-within-mvtec-held-out-check)).
    - *Supported if:* on the held-out 7 categories, the DEV-chosen strategy
      still beats random with a CI excluding 0, and the drop versus its DEV-half
      performance is smaller than the median support IQR.
    - *Rejected if:* the advantage disappears on unseen categories — which would
      mean strategy choice is category-specific, and would substantially weaken
      any recommendation before VisA is even consulted.
    - *Why this matters:* it is a cheap early warning. If H3c fails, H3a is very
      unlikely to succeed, and we learn that without spending the single frozen
      VisA evaluation.

### RQ4 (OPTIONAL) — Contaminated support sets

*How fast does performance degrade when one of k support images is not normal?*

- **H4.** Degradation scales with contamination fraction 1/k, so k=1 is
  catastrophic and k=8 is tolerable.
- Marked optional; runs only if RQ1–RQ3 complete with budget to spare.
- **Contaminant sources must be leakage-free** — see
  [§2.5](#25-rq4-contamination-without-leakage).

---

> **Dataset facts** — category names, per-category counts, folder layouts,
> licences and how to obtain each dataset are verified in
> [datasets.md](datasets.md). The split rule in §2.3 below is confirmed there
> against MVTec's official directory names.

## 2. Protocol

### 2.1 What each split may be used for

| Dataset | Categories | Split | Permitted use |
|---|---|---|---|
| MVTec AD | DEV (8) | `train/good` | Support sampling; all label-free selection (K-means, coreset); feature caching |
| MVTec AD | DEV (8) | `test` (+ masks) | **Measurement and configuration selection.** Labels read freely. See [§2.2](#22-the-honest-statement-about-mvtec-ad) |
| MVTec AD | HELD-OUT (7) | `train/good` | Support sampling and label-free selection only |
| MVTec AD | HELD-OUT (7) | `test` (+ masks) | **Scored once**, with the DEV-chosen config. See [§2.3](#23-within-mvtec-held-out-check). Also scored once before that, in sanity-check stage B, with AnomalyDINO's externally fixed configuration ([§2.3](#23-within-mvtec-held-out-check), amended 2026-12-23) |
| VisA | all (12) | `train/good` | Support sampling and label-free selection only |
| VisA | all (12) | `test` (+ masks) | **Scored once**, with the configuration frozen and committed beforehand |

The category split is fixed in [§2.3](#23-within-mvtec-held-out-check) by a
deterministic, pre-registered rule.

### 2.2 The honest statement about MVTec AD

**It is not possible to choose a configuration on MVTec AD without reading its
test labels.** Selecting a configuration requires measuring detection
performance; measuring it requires anomalous examples; MVTec AD's `train/good`
split contains none. There is no way around this that does not amount to
pretending.

So, plainly:

- **MVTec AD is the development set.** Its test labels are read for analysis and
  for choosing the configuration and strategy. Every MVTec AD number in the
  report is labelled **"development — configuration was selected using these
  labels"** and is **not** presented as a clean comparison against published
  MVTec AD results. Comparing our MVTec numbers to AnomalyDINO's as if both were
  held-out would be dishonest, and we will not do it.
- **VisA is the frozen transfer test.** It is read exactly once, after the
  configuration is fixed and committed. This is the only number in the project
  that carries the force of a *cross-dataset* held-out result.
- **The concession is contained, not total.** [§2.3](#23-within-mvtec-held-out-check)
  splits MVTec's categories so that 7 of 15 are also held out, giving a
  within-dataset held-out estimate before VisA is touched.

Note what *is* clean even on MVTec: the three **selection strategies themselves
are label-free**. Random, K-means medoids and greedy coreset all operate on
`train/good` features alone. Only the *choice between* them uses labels.

### 2.3 Within-MVTec held-out check

[§2.2](#22-the-honest-statement-about-mvtec-ad) concedes that MVTec AD cannot be
a held-out test, because selecting a configuration there reads its test labels.
That concession is unavoidable *across the whole dataset*, but it can be
contained: split the **categories** into two halves, select on one, and report on
the other. The second half then gives a **held-out estimate within MVTec AD**,
available *before* VisA is touched.

**The split is pre-registered here, by a documented rule, before any run.**

**Rule.** Partition MVTec AD's 15 categories into its two standard groups —
5 textures and 10 objects — sort each group alphabetically, and assign categories
**alternately**, starting with DEV. No seed, no randomness, no reference to any
performance figure: the assignment is a deterministic function of the category
names alone, and anyone can re-derive it.

| Group | DEV (select here) | HELD-OUT (report here) |
|---|---|---|
| Textures | carpet, leather, wood | grid, tile |
| Objects | bottle, capsule, metal_nut, screw, transistor | cable, hazelnut, pill, toothbrush, zipper |
| **Total** | **8 categories** | **7 categories** |

The 3/2 texture split is forced: there are five textures, so no even division
exists. Objects divide 5/5. Balance between textures and objects is preserved in
both halves (DEV 3:5, HELD-OUT 2:5).

**What each half is for.**

- **DEV half (8 categories):** everything in stages 1-4 — sensitivity, strategy
  comparison, backbone, resolution, masking. Test labels are read. The winning
  strategy and configuration are chosen **here and only here**.
- **HELD-OUT half (7 categories):** scored **once**, with the DEV-chosen
  configuration, **before** the VisA freeze. Apart from sanity-check stage B
  (below), its test labels are not read until that single run.

**Amendment, 2026-12-23: the sanity check's stage B** (author's decision,
PR #8 review).

- **What stage B is.** The AnomalyDINO reproduction compares against a
  published mean over all 15 categories ([sanity_check.md](sanity_check.md)).
  So its stage B scores the HELD-OUT test sets.
- **It happens once.** It uses AnomalyDINO's externally fixed configuration
  (`configs/fewshot/anomalydino_default.yaml`). It runs **before any
  configuration selection**, and selects nothing.
- **It runs only after stage A passes.** Stage A runs the same check on the
  DEV categories only, at 672, against the paper's per-category Table 6. All
  debugging of a failure happens there, on DEV.
- **It runs at a tagged commit.** `scripts/run_sweep.py` refuses to start
  stage B unless stage A's verdict is a PASS for the same code.
- **Code changes after stage B.** Any change to the code after seeing stage B's
  results must be a documented bug fix, re-verified on DEV first (stage A
  again), and disclosed in the report next to every affected number.
- **Stage B informs no configuration choice.** Its held-out per-category values
  are not used for any choice in stages 1–4.
- **Disclosure with stage 4b.** The stage 4b held-out estimate is reported with
  the statement that these test sets were scored once before, with a fixed
  external configuration.

**What this does and does not buy us.** It is a genuine held-out estimate *within
one dataset* — it tests whether a configuration chosen on some categories
transfers to unseen categories of the same dataset, at the same capture
conditions and the same annotation convention. It is **not** a substitute for
cross-dataset transfer. **VisA remains the untouched transfer test**, read once,
after the freeze in [§2.4](#24-freezing-before-visa), and it is the only result
in the project that carries cross-dataset force.

So the project has three tiers of evidence, and the report must label every
number with its tier:

| Tier | Scope | What it supports |
|---|---|---|
| **Development** | MVTec AD, DEV half (8 cats) | Analysis and configuration selection. No held-out claim |
| **Held-out (within-dataset)** | MVTec AD, HELD-OUT half (7 cats) | Generalisation to unseen *categories* |
| **Frozen transfer** | VisA (12 cats) | Generalisation to an unseen *dataset* |

**A consequence of the rule, recorded rather than fixed.** The pre-registered
split puts three categories that the literature flags as difficult or
high-variance — *capsule* (named in AnomalyDINO App. B.2 p. 14 as the worked
failure case), *screw* and *transistor* — into the DEV half, while HELD-OUT gets
*cable* and *pill*. DEV is therefore likely skewed harder, and the HELD-OUT half
may show *lower* support-draw variance for reasons that have nothing to do with
generalisation.

We accept this rather than rebalancing. Rebalancing by difficulty would require
knowing difficulty, which means consulting results first — exactly the peeking
the pre-registration exists to prevent. The skew is instead stated as a
limitation, and the held-out comparison is reported **per category** as well as
in aggregate, so a reader can see where the difference comes from.

*(Category names and the 5-texture/10-object grouping follow the MVTec AD paper:
Bergmann, Fauser, Sattlegger & Steger, CVPR 2019,
[doi:10.1109/cvpr.2019.00982](https://doi.org/10.1109/cvpr.2019.00982). All 15
names were cross-checked against AnomalyDINO's per-category tables. The exact
directory names must still be confirmed against `DATA_ROOT` at first
extraction — if they differ, the rule is re-applied to the actual names and the
resulting split committed before any scoring.)*

### 2.4 Freezing before VisA

Before any VisA test image is read:

1. The winning configuration is written to `configs/frozen/visa_transfer.yaml`.
2. That file is committed, and its SHA-256 plus the commit hash recorded.
3. Only then is the VisA evaluation script run.
4. The resulting file records the frozen config hash, so the ordering is
   auditable after the fact.

If VisA is ever re-run with a changed configuration, **both runs are reported**,
with the reason. Silent re-runs are the failure mode this guards against.

### 2.5 RQ4: contamination without leakage

Drawing contaminants from the test anomalous split would read test data to build
the model, breaching rule 2 of CLAUDE.md — even if described as "only
contamination". Admissible sources, in order of preference:

1. **Synthetic corruption of `train/good` images.** Cut-paste from *other
   `train/good`* images, local blur, scratch synthesis. Leakage-free. Limitation
   to state: synthetic defects are not real defects.
2. **Cross-category `train/good` images.** Insert a normal image from a different
   category. Leakage-free; measures robustness to a gross support error rather
   than a subtle defect.
3. **A held-out anomalous split carved from train**, where the dataset provides
   anomalous training images. **MVTec AD's train split is normal-only, so this is
   unavailable there** and must not be faked by borrowing from test.

The contaminant source is recorded in every results file.

### 2.6 Draws, seeds and manifests

- **Draws:** N = 30 per (category, k, strategy) in reference-configuration cells;
  N = 10 in secondary cells ([§5](#5-compute-plan)).
- **Seeds:** `1000 … 1029`, fixed and shared across strategies, so that
  strategy comparisons use **common random numbers** — the same candidate pool
  ordering feeds every strategy at a given seed. This makes the comparison
  paired and much tighter than independent sampling.
  - For deterministic strategies (K-means medoids, greedy coreset) the seed
    controls initialisation (k-means++ init, coreset start point), so there is
    still a genuine distribution to measure rather than a single point.
- **Support manifests.** Every draw writes a JSON manifest, per rule 2:

```
results/manifests/{dataset}/{category}/k{K}_{strategy}_seed{SEED}.json
  dataset, category, k, strategy, seed
  support_files      : [relative paths, sorted]
  support_sha256     : hash of the sorted file list
  backbone, resolution, masking
  config_path, config_sha256
  git_commit
  created_utc
```

A run that cannot write its manifest fails rather than proceeding.

The manifests behind any reported result are **committed to git**
(`results/manifests/` is tracked; the rest of `results/` is not) and contain
file names and metadata only, never image data. **Output from a dirty working
tree (`git_dirty` true or unknown) never backs a reported result.** Such runs
are allowed only for exploratory work, labelled `exploratory: true`, and the
reporting code refuses them unless explicitly told the aggregate is
exploratory. See ADR-012 in [decisions.md](decisions.md). The seed-to-support
derivation is ADR-011.

---

## 3. Metrics and reporting

### 3.1 Metrics

| Metric | Level | Where computed |
|---|---|---|
| **Image AUROC** | image | **Every cell.** Primary endpoint |
| Pixel AUROC | pixel | Reference-config cells and the frozen VisA run only |
| AUPRO | pixel | Reference-config cells and the frozen VisA run only |
| Latency (ms/image) | system | Reference config, batch=1, after warm-up, median of 100 |
| Peak GPU memory (MB) | system | `torch.cuda.max_memory_allocated`, per config |

**At what resolution.** Pixel AUROC and AUPRO are computed at the **native
ground-truth resolution**: the anomaly map is upsampled to the mask and the mask
is never resized. Recorded as
[ADR-010](decisions.md#adr-010--pixel-metrics-are-computed-at-native-ground-truth-resolution),
configured by `eval.pixel_metric_resolution` in
[configs/eval.yaml](../configs/eval.yaml). Neither PatchCore nor AnomalyDINO
*states* the resolution it scores at, but their code settles it: **AnomalyDINO
already evaluates at native resolution**, while PatchCore scores at 224x224 with
the masks resized and cropped alongside the images. The resolution is therefore
stated in every pixel-metric table rather than assumed.

A secondary `patchcore_224` setting reproduces PatchCore's geometry for baseline
sanity checks only, always labelled as such. Note that **PatchCore's repository
contains no PRO implementation at all**, so no AUPRO comparison against it is
like-for-like.

**Why pixel metrics are not computed everywhere.** AUPRO requires per-region
overlap at many thresholds and is far more expensive than image AUROC. Computing
it on all ~17k cells would likely dominate total cost for a secondary endpoint.
Restricting it to reference cells plus the frozen VisA run keeps the primary
question (RQ1, image AUROC) affordable. This is a deliberate scope cut, recorded
here so it is not mistaken for an omission.

### 3.2 How variance and spread are reported

For each (category, k, strategy, configuration), over the N draws:

- mean, std, **min, Q1, median, Q3, max**, IQR, and **best − worst spread**;
- aggregated across categories as the *median of per-category statistics*, never
  a mean of means, which hides heavy-tailed categories such as *Capsule*;
- always plotted as a distribution (box or strip plot per k), not as a bar chart
  with error bars.

**Oracle best / worst is reporting-only.** Identifying which draw was best
requires test labels. It therefore may be reported as an *upper bound on what
support selection could ever achieve*, and must **never** be used to choose a
support set, a strategy, or a configuration. Every table containing an oracle
column is labelled `ORACLE — uses test labels, not achievable in deployment`.

### 3.3 Comparability caveats carried from the literature review

- AnomalyDINO's published ± std comes from the first-k/second-k/third-k training
  slices (Section 4, "Evaluation Metrics", footnote 4, p. 6 of v3), **not** from
  random draws. Any side-by-side with our figures states this. Our sanity-check
  configs use the same slices (ADR-011 amendment); our experiments never do.
- "k-shot" is not consistently defined across papers; VisionAD argues it should
  count samples rather than images. We count **images**, and say so.

---

## 4. Statistical analysis plan

Pre-registered before any run. The purpose is to decide whether a difference
between configurations is larger than support-draw noise — which is the central
question, so it is the statistics, not a formality.

### 4.1 Primary analysis: variance decomposition

The direct answer to "how much comes from support choice rather than method" is
a **variance-components model** on image AUROC:

```
AUROC ~ 1 + (1 | category) + (1 | category:draw) + strategy + backbone
        + resolution + masking + augmentation + k
```

Report the estimated variance attributable to **support draw within category**
against the fixed-effect differences between configurations. The headline
quantity is the **ratio**

> σ²(support draw) ÷ (effect of the configuration change under test)

If that ratio exceeds 1, the configuration difference is inside the noise the
field is currently averaging over with three runs. This single number answers
RQ1's "does the protocol support its own conclusions".

### 4.2 Paired comparisons between strategies

Because strategies share seeds (common random numbers), compare them **paired by
(category, seed)**:

- statistic: mean paired difference in image AUROC;
- interval: **bias-corrected and accelerated (BCa) bootstrap 95% CI**, 10,000
  resamples, resampling **categories** (the unit of generalisation), not draws;
- decision rule, both conditions required:
  1. the 95% CI excludes 0, **and**
  2. the point estimate exceeds the practical threshold **δ = 0.5 image-AUROC
     points**.

**Why δ = 0.5.** It sits between the two margins visible in AnomalyDINO's own
Table 2 — the 0.1-point 448-vs-672 gap at 4 shots, and the 3.5-point
WinCLIP+ gap at 1 shot. A gain below 0.5 is not a basis for recommending a
selection strategy to a practitioner, even if statistically detectable. δ is
fixed now so it cannot be moved to make a result significant.

### 4.3 Multiple comparisons

Three strategies and three backbones give several pairwise tests per k.
**Holm–Bonferroni** correction within each family (strategies; backbones),
families declared in advance. The primary endpoint is a single pre-declared
comparison: *greedy coreset vs random, image AUROC, k = 4, reference
configuration*. Everything else is secondary and labelled as such.

### 4.4 Guards against fooling ourselves

- N = 30 and the endpoint are fixed before running; no stopping when a result
  looks good.
- No metric is swapped for another after seeing results. If image AUROC shows
  nothing and pixel AUROC does, that is reported as a secondary, exploratory
  finding.
- Negative results are written up. H2b is expected to be rejected
  ([§1](#1-research-questions-and-hypotheses)); that expectation is on record.
- All analysis scripts are seeded and committed; the bootstrap seed is recorded.

---

## 5. Compute plan

### 5.1 Factor grid, and why the full factorial is not run

Full factorial over the requested factors, MVTec AD only:

```
15 categories × 4 k-values × 3 strategies × 3 backbones
   × 2 resolutions × 2 masking × 2 augmentation × 30 draws  =  129,600 evaluation cells
```

A rough FLOP model (patch features cached, scoring = one cdist per cell) puts a
k=8 cell at roughly 0.5 s for ViT-S/14 @448 and 4.7 s for ViT-B/14 @672. So the
grid is **not** compute-bound in the way I first assumed — scoring is cheap once
features are cached. The binding constraints are different:

1. **Kaggle session limits** (~12 h/session, ~30 GPU-h/week) force
   checkpointing and resumability, not a smaller grid.
2. **Disk.** Caching all of MVTec at ViT-S/14 @448 in fp16 is ≈ 4.2 GB; at
   ViT-B/14 @672 it is ≈ 4× that, per pass. Caching **per category** and
   discarding after keeps the working set under ~2 GB.
3. **AUPRO cost** on pixel metrics, handled by the scope cut in
   [§3.1](#31-metrics).

Even so, a full factorial is the wrong design *scientifically*: it spends most of
its cells on interactions nobody asked about, and it delays RQ1 — the result that
cannot come back empty — until the end.

### 5.2 Proposed design: staged, anchored on a reference configuration

**Reference configuration:** DINOv2 ViT-S/14, resolution 448, masking on
(AnomalyDINO's per-category table), rotation augmentation off, exact PyTorch
kNN per [decisions.md](decisions.md). Config:
`configs/fewshot/dinov2_vits14_448.yaml`.

| Stage | What varies | Draws | Cells | Purpose |
|---|---|---|---|---|
| 1 | k × strategy at reference config | 30 | 2,880 | **RQ1 + RQ2 core.** Bankable on its own |
| 2 | backbone (ViT-B/14, WRN-50) | 10 | 1,920 | RQ1c, ViT vs CNN |
| 3 | resolution (672) | 10 | 960 | Configuration factor |
| 4 | masking off | 10 | 960 | Configuration factor |
| 4c | rotation augmentation on (AnomalyDINO "agnostic") | 10 | 960 | Configuration factor; **H1d** |
| 4b | **MVTec HELD-OUT (7 cats), DEV-chosen config** | 30 | 2,520 | **RQ3c.** Within-dataset held-out |
| 5 | **VisA, frozen config** | 30 | 4,320 | **RQ3a.** Cross-dataset frozen transfer |
| | | | **20,400** | ≈ 8× fewer MVTec cells than full factorial |

Stages 1–4 run on the **DEV half only** (8 categories), which is why their cell
counts are lower than a 15-category sweep would give. Order matters: stage 1
first, so that if everything later is lost, RQ1 still stands. Stage 4b runs after
stages 1–4 settle the configuration and before the freeze; stage 5 runs only
after the freeze in [§2.4](#24-freezing-before-visa).

Runs that are **not cells of this design**, and never enter its analysis:

- **Sanity check, before stage 1:** `configs/fewshot/anomalydino_default.yaml`
  and `anomalydino_default_672.yaml`. Together they are the setting of
  AnomalyDINO's published MVTec AD few-shot table (arXiv 2405.14529v3, Table 2):
  - ViT-S/14 at 448 and at 672;
  - their "agnostic" preprocessing, i.e. their masking table and rotation of
    every support image;
  - k ∈ {1, 2, 4, 8, 16};
  - three runs whose support images are the first, second and third k
    `train/good` file names. These use AnomalyDINO's slice selection, which
    only sanity checks may use (ADR-011 amendment). Their run indices 0–2
    take the place of the seeds 1000–1029 of §2.6.

  Our MVTec AD numbers should land near the ones AnomalyDINO publishes for
  that setting. If they do not, the pipeline is investigated before stage 1
  is trusted. Their figures stay theirs and are never reported as ours.
  The check runs in two stages, with a pass criterion approved before any run
  ([sanity_check.md](sanity_check.md); amended 2026-12-23):
  - **Stage A:** the 672 config on the 8 DEV categories, against Table 6 per
    category.
  - **Stage B:** only after stage A passes, the 448 config on all 15
    categories, once, against Table 2. This is the single pre-selection scoring
    of the HELD-OUT test sets ([§2.3](#23-within-mvtec-held-out-check)).
  - **A FAIL triggers investigation, never tuning.** A failing value is
    reclassified as an explained deviation only by a controlled DEV experiment
    that switches exactly one ADR-014 deviation, as pre-registered in
    [sanity_check.md](sanity_check.md).
- **Baseline, alongside stage 2:** `configs/fewshot/wrn50_256_patchcore_baseline.yaml`,
  WideResNet-50 with PatchCore's own scoring.
- **Precision check, on the first real run:**
  `configs/fewshot/dinov2_vits14_448_float32.yaml`, the reference configuration
  with a float32 feature cache, to measure what the fp16 cache of §5.4 changes
  (ADR-014).

Every results file records its `purpose` (`experiment`, `baseline`,
`sanity_check`, `precision_check`). The aggregation code
(`fsad.eval.aggregate.aggregate_results` / `summarise_results`) refuses records
of different purposes unless mixing is explicitly allowed. Even then, it never
puts `sanity_check` or `precision_check` records into an aggregate with
`experiment` records. These runs therefore cannot enter the design's
aggregates.

### 5.3 Which factors to cut, and why

Asked for explicitly. In the order I would cut them:

1. **Masking for WideResNet-50 — cut outright.** AnomalyDINO's masking
   thresholds the first PCA component of *DINOv2* patch features; it is not
   defined for a CNN backbone. Including that cell would mean inventing a
   different masking method and calling it the same factor.
2. **Full factorial → one-factor-at-a-time around the reference config.** Turns a
   product into a sum. Costs the interaction terms; nothing in RQ1–RQ3 asks for
   them, and with 15 categories we have no power to estimate them anyway.
3. **Resolution tested only on ViT backbones.** WRN-50's resolution convention
   differs (stride/receptive field rather than patch size), so a shared
   "resolution" factor would not mean the same thing across backbones.
4. **Draws: 30 in stage 1, 10 in stages 2–4.** 30 supports an IQR estimate; 10
   suffices to confirm a direction once stage 1 has established the scale.
5. **Pixel metrics restricted** as in [§3.1](#31-metrics).
6. **If still over budget: drop ViT-B/14.** The backbone question in H1c is "ViT
   versus CNN", not "which ViT size". Keeping ViT-S/14 and WRN-50 answers it;
   ViT-B/14 is a nice-to-have scaling point.

I would **not** cut k values. k is the cheapest factor and the variance that RQ1
is about is concentrated at k = 1 and 2.

### 5.4 Caching

Features are extracted **once per (image, backbone, resolution)** and cached in
fp16, **per category**, then discarded before the next category. Extraction
passes: 3 backbones × 2 resolutions = 6 over MVTec, and 1 over VisA at the frozen
config. Every cache file records the backbone, resolution, preprocessing and
commit that produced it, so a stale cache cannot silently contaminate a run.

With rotation augmentation on (stage 4c), each support image contributes 8
rotated views, each needing its own forward pass. These are cached per image,
and only for images some draw actually used, never for the whole training set:
8 rotations of every training image would be 8× the plain cache on disk. They
come from `train/good` only, like the support itself.

### 5.5 Honest estimate

**Scoring:** ~17k cells at 0.5–2 s ⇒ roughly **2–10 GPU-hours**.
**Extraction:** 6 MVTec passes + 1 VisA pass over roughly 5k and 11k images,
plus 8 forward passes for every distinct support image used in stage 4c (not yet
estimated; at most 8× the DEV categories' training images).
**Total estimate: well inside 30 GPU-h/week; the plan is bounded by session
management and disk, not FLOPs.**

Caveats that make this an estimate and not a result: the cost model is a FLOP
approximation with an assumed efficiency factor; image counts are approximate
and must be recomputed from `DATA_ROOT`; I/O and JPEG decode are excluded; AUPRO
cost is not modelled. **The first real extraction pass must re-measure this and
the plan updated.** If the measured cost is more than ~3× the estimate, apply
cut 6 and then reduce stage 1 to k ∈ {1, 4}.

---

## 6. Deliverables

Mapped onto the original project plan.

| # | Deliverable | Content | Depends on |
|---|---|---|---|
| D1 | **Baselines** | Faithful patch-kNN on DINOv2 and WRN-50, exact PyTorch kNN, chunked, tested against `sklearn.NearestNeighbors` per [decisions.md](decisions.md). CPU smoke test on a few images | — |
| D2 | **Support-selection module** — *the "proposed modification"* | `fsad.data.support`: random, K-means medoids, greedy coreset, behind one interface, label-free, manifest-writing | D1 |
| D3 | **Sensitivity + selection study** | Stages 1–4; distributions, variance decomposition, paired CIs | D1, D2 |
| D3b | **Within-MVTec held-out check** | Stage 4b: DEV-chosen config scored once on the 7 held-out categories, reported per category and in aggregate | D3 |
| D4 | **Frozen transfer study** | Stage 5 on VisA after the freeze | D3b |
| D5 | **Heatmaps** | Qualitative anomaly maps, including deliberately chosen *worst-draw* failure cases — the honest version, not only the flattering ones | D1 |
| D6 | **FastAPI service** | `app/api`: load a frozen config + support manifest, score an uploaded image, return score and heatmap | D1, D2 |
| D7 | **Streamlit UI** | `app/ui`: pick category, k and strategy; show the resulting support set, heatmap and score; a "resample support" control that makes the variance visible | D6 |
| D8 | **Docker** | `docker/`: CPU image reproducing the smoke test; documented GPU path | D1 |
| D9 | **README** | Numbers only from `results/`, each traceable to config + seed + commit | D3, D4 |
| D10 | **Report** | `docs/report/`; figures generated from `results/`, none typed by hand | all |

D2 is the "proposed modification" in the original plan's sense — but see
[§8](#8-what-is-novel-and-what-is-not): it is a **reimplementation and
controlled comparison** of published strategies, not a new one, and must be
described that way throughout.

---

## 7. Optional stretch: learned few-shot adaptation

Only after D1–D4. The point is that it is evaluated **inside the same framework**
rather than as a separate headline.

**What.** A lightweight adapter on frozen features — a linear projection or a
two-layer MLP, on the order of 10⁵ parameters — trained **category-agnostically**
in the style of RegAD / CAReg / ResAD: train across MVTec AD categories
leave-one-category-out, then apply to the held-out category with only its k
support images, no per-category retraining.

**How it is evaluated.** Identical support draws, identical seeds, identical
metrics, identical variance decomposition. The adapter is just another level of
the `backbone`/`configuration` factor.

**The complication to handle explicitly.** Training adds a *second* source of
randomness. Support-draw variance and training-seed variance must be separated,
or a noisy adapter will look like a sensitivity result:

```
AUROC ~ 1 + (1 | category) + (1 | category:support_draw)
        + (1 | training_seed) + adapter
```

requiring ≥ 5 training seeds per adapter configuration. If that does not fit the
budget, the stretch is dropped rather than run underpowered.

**Leakage risk, flagged now.** Leave-one-category-out training on MVTec AD reads
test labels from the *other* categories. That is acceptable for a development-set
result but means an adapter result on MVTec DEV is doubly development-only.

**Where an adapter is evaluated — settled.** Per
[ADR-003](decisions.md#adr-003--the-single-frozen-visa-evaluation-is-spent-on-rq3),
the frozen VisA evaluation is spent on RQ3, not on the adapter. An adapter is
therefore evaluated on the **MVTec HELD-OUT half**, and any VisA figure for it is
labelled **post-hoc** and reported separately.

---

## 8. What is novel and what is not

Consistent with [literature_review.md §2.1](literature_review.md#21-reference-set-selection--a-distinct-already-active-sub-thread).

### Not novel — do not claim

| Claim | Established by |
|---|---|
| Few-shot results depend strongly on which reference images are chosen | **AnomalyDINO itself** — App. A p. 12 (names *Capsule*, *Cashew*, *PCB4*); App. B.2 "The importance of informative reference samples", p. 14 |
| Variance is worst at 1–2 shots and falls as references are added | AnomalyDINO App. A p. 12; App. B.2 p. 14 |
| Random selection is questionable; KMeans clustering is a sensible alternative | **ResAD** App. A.2, pp. 14–15 (NeurIPS 2024 spotlight) — proposed, not evaluated |
| Greedy coreset over DINOv2 CLS features instead of random sampling | **SuperAD** pp. 3, 5 — implemented |
| Random vs K-means vs greedy coreset vs sequential coreset, compared | **RareCLIP** (ICCV 2025) — online zero-shot patch-bank setting |
| Diversity-aware selection lowers variance versus random | **SubtleDC** (CVPRW 2026) — CNN backbones, quantization |
| Diversity/coreset selection yields only small average gains | **Geometry over Density** — ≈ +1.0 AUROC, few-shot cross-domain OOD |
| DINOv2 patch-kNN is a strong training-free few-shot detector | **AnomalyDINO** (WACV 2025); also SubspaceAD (CVPR 2026), FoundAD |

### Novel, stated conservatively

1. **A like-for-like comparison** of random, K-means medoids and greedy coreset
   under **one identical DINOv2 patch-kNN pipeline**, at matched small k, over
   **30 draws** rather than the 1–3 repeats used throughout the field.
2. **A variance decomposition** that places support-draw noise next to the
   configuration effects it is competing with, and asks directly whether
   three-run reporting supports the rankings built on it. No prior work
   formulates this as the measurement.
3. **A frozen cross-dataset transfer test** of a *selection strategy and
   configuration* — chosen on MVTec AD, applied unchanged to VisA, scored once.
   SuperAD, RareCLIP and SubtleDC each fix a strategy and report on the datasets
   they developed on.
4. **A documented, leakage-free contamination protocol** for the extreme
   few-shot regime (optional RQ4).

### Honest limits

- This is a measurement study. If a new method is required, this plan does not
  provide one.
- The sub-area has at least six papers touching it; our margin is design rigour
  and scope, not priority.
- The most likely headline is *"support choice matters roughly as much as the
  literature already says, selection mainly tightens variance rather than
  raising the mean, and the field's three-run protocol is thinner than the
  margins it reports"*. That is a defensible workshop-level contribution and
  should not be oversold as more.
- MVTec AD **DEV** results are development-only by construction
  ([§2.2](#22-the-honest-statement-about-mvtec-ad)). The MVTec **HELD-OUT**
  categories give a within-dataset held-out estimate
  ([§2.3](#23-within-mvtec-held-out-check)), which is weaker than cross-dataset
  evidence because capture conditions and annotation convention are shared. Only
  VisA carries cross-dataset held-out force, and only once.

---

## 9. Decisions and remaining open items

The questions this section previously posed are now **recorded decisions**: the
project is self-directed and the author decides. They
live in [decisions.md](decisions.md) with their reasoning, and are summarised
here:

| Question | Decision | Recorded as |
|---|---|---|
| Measurement study or novel method? | **Rigorous empirical study + a label-free support-selection module as the proposed modification.** Learned adapter is stretch-only | ADR-002 |
| What does the single frozen VisA evaluation buy? | **RQ3, configuration transfer.** An adapter, if built, is evaluated on the MVTec held-out half; any VisA number for it is labelled post-hoc | ADR-003 |
| Is the DEV/HELD-OUT difficulty skew acceptable? | **Accepted as pre-registered**, reported per category, listed as a limitation | ADR-004 |
| MVTec LOCO and MVTec AD 2 scope | **Stretch-only** | ADR-005 |
| Practical threshold δ | **0.5 image-AUROC points**, fixed before any run | ADR-006 |
| Number of support draws | **N = 30 in stage 1**, not 50 | ADR-007 |
| RQ4 contaminant source | **Synthetic corruption of `train/good`**, with cross-category as a sanity check | ADR-008 |
| Whether to run the H3b post-hoc VisA sweep | **Deferred.** May be run only after all main results are written up and committed, and only labelled post-hoc | ADR-009 |

**All nine decisions are settled as of 2026-12-22**; none is left open. Five were
first drafted by Claude under the CLAUDE.md principles — no test leakage,
honesty over impressiveness, feasibility on Kaggle — and were then approved as
written by the author; [decisions.md](decisions.md) records which, so the
reasoning stays auditable.

Two of them bind what may be *run*, not merely what is reported, and are
restated here at the point of use:

- **δ = 0.5 image-AUROC points and N = 30 draws are fixed before the first run**
  (ADR-006, ADR-007). Neither may be changed after results are seen; the one
  permitted exception is written into ADR-007 — if stage 1's intervals straddle
  δ, stage 1 is extended *before* the configuration sweeps are trusted.
- **The H3b sweep is not run during the main study** (ADR-009). If it is ever
  run, the main results must already be written up and committed first, and the
  sweep is labelled post-hoc.
