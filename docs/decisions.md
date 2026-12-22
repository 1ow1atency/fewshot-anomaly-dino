# Decision log

Short records of choices that shaped the project, kept so the report and any
reader can see *why* something is the way it is. Newest first.

Each entry states the decision, what forced it, and what it commits us to.

This is a self-directed project with no supervisor: **Ali Ekram is the
decision-maker.** Entries are marked either **Decided** (the author has chosen)
or **Proposed** (drafted by Claude under the [CLAUDE.md](../CLAUDE.md)
principles — no test leakage, honesty over impressiveness, feasibility on a
single 16 GB GPU — and awaiting the author's review). A Proposed entry is
recorded so the reasoning is auditable; it is not settled, and nothing should be
built on it without a decision. ADR-001 to ADR-009 are Decided; where one was
first drafted as a proposal, its status line says so. **ADR-010 is Proposed and
awaits review.**

Decisions here are binding on the plan. Where a decision constrains what may be
run or reported, the constraint is repeated in
[research_plan.md](research_plan.md) so it is visible at the point of use.

| ID | Subject | Status |
|---|---|---|
| ADR-001 | Nearest-neighbour search in PyTorch, not faiss | Decided |
| ADR-002 | Main contribution: empirical study + support-selection module | **Decided** |
| ADR-003 | The single frozen VisA evaluation is spent on RQ3 | **Decided** |
| ADR-004 | DEV/HELD-OUT difficulty skew accepted as pre-registered | **Decided** |
| ADR-005 | MVTec LOCO and MVTec AD 2 are stretch-only | **Decided** |
| ADR-006 | Practical threshold δ = 0.5 image-AUROC points | **Decided** |
| ADR-007 | N = 30 support draws in stage 1, not 50 | **Decided** |
| ADR-008 | RQ4 contaminants come from synthetic corruption of train/good | **Decided** |
| ADR-009 | The H3b post-hoc VisA configuration sweep is deferred | **Decided** |
| ADR-010 | Pixel metrics are computed at native ground-truth resolution | *Proposed* |

---

## ADR-010 — Pixel metrics are computed at native ground-truth resolution

**Status: Proposed** (2026-12-22, Claude) — awaiting review.

**Decision.** Pixel AUROC and AUPRO are computed at the **ground-truth mask's own
resolution**. The anomaly map is bilinearly upsampled to the mask; **the mask is
never resized**. Config key `eval.pixel_metric_resolution`, default `native`
([configs/eval.yaml](../configs/eval.yaml)), implemented in
`fsad.eval.resolution.prepare_pixel_metric_inputs`. An integer value resizes both
to that square instead, for sensitivity checks only.

**Why.** Four reasons, strongest first.

1. **The official scorer requires it.** MVTec's evaluation README states that
   anomaly maps "must contain real-valued anomaly scores and their size must
   match the one of the original dataset images". `native` is therefore the only
   setting whose numbers can be checked directly against the official tool —
   which matters, because that tool is the reference this project's AUPRO is
   pinned to (see `tests/test_metrics.py` and
   [datasets.md §1.7](datasets.md#17-metric-detail-from-the-official-scorer)).

2. **Downsampling a mask deletes regions, and AUPRO counts regions.** A 2x2
   defect in a 256x256 mask disappears entirely under nearest-neighbour
   reduction to 16x16. It does not become a blurred region contributing a low
   overlap — it leaves the denominator, and the score goes *up*. AUPRO exists
   precisely to stop a detector being rewarded for ignoring small defects, so a
   preprocessing step that removes small defects defeats the metric. This is
   demonstrated, not asserted: `test_resizing_masks_warns_when_regions_disappear`
   constructs the case, and the helper warns with the count whenever it happens.

3. **The comparability argument for resizing is weaker than it appears.** It
   would be a good reason if the literature had a stated convention to match. It
   does not. Checked directly: **neither PatchCore nor AnomalyDINO states the
   resolution at which it computes pixel AUROC or PRO, nor whether ground-truth
   masks are resized.** Both state only that the patch-level map is bilinearly
   upsampled and Gaussian-smoothed with sigma = 4 (PatchCore §3.3, AnomalyDINO
   §3.1). PatchCore's phrase is "to match the original input resolution", which
   is ambiguous between the network input and the dataset image. Both report
   that localisation improves with higher *input* resolution, which is consistent
   with scoring at map resolution but does not establish it. So matching a
   resized convention would mean guessing at an unstated one; stating ours
   plainly is strictly better than silently adopting a convention that may not
   exist.

4. **Cost is already bounded.** [research_plan.md §3.1](research_plan.md#31-metrics)
   restricts pixel metrics to reference-config cells and the frozen VisA run, so
   native resolution applies to a small fraction of the ~19,440 cells. The
   expensive part of AUPRO is the threshold sweep, not the pixel count, and
   `pixel_auroc` holds 1 MiB regardless of resolution. Native costs roughly 16x
   the pixels of a 256x256 evaluation on a 1024x1024 category, on a job already
   scoped to run a handful of times.

**The cost we accept.** Upsampling blurs region boundaries, so a *perfect* coarse
prediction cannot score exactly 1.0: a map marking precisely the right block
reaches about 0.998 AUPRO, not 1.000 (`test_prepared_inputs_feed_the_metrics`).
This is a real penalty, and a coarse-grid method pays more of it than a
fine-grid one. It is accepted because it is **uniform and small** — every method
pays it in proportion to its output resolution, which is a genuine property of
the method, not an artefact. Mask downsampling, by contrast, is not uniform: it
biases comparisons in favour of detectors that miss small defects. A small
honest penalty beats a bias.

**Commits us to.**

- Stating the evaluation resolution in **every** table that reports pixel AUROC
  or AUPRO, since the literature does not state its own.
- Not comparing our pixel-level numbers against published ones without that
  caveat attached — this joins the comparability caveats already in
  [research_plan.md §3.3](research_plan.md#33-comparability-caveats-carried-from-the-literature-review).
- Reporting any resized run as a sensitivity check, never as a headline.

**Still open, deliberately.** The Gaussian smoothing both papers apply before
scoring (sigma = 4) is part of *producing* the map, not of scoring it, and is not
settled here. It belongs with the scorer configuration and should get its own
decision once the pipeline exists.

---

## ADR-009 — Defer the H3b post-hoc VisA configuration sweep

**Status: Decided by Ali Ekram, 2026-12-22** (proposed by Claude, approved as written).

**Decision.** Do **not** run the H3b sweep (tuning configurations *on* VisA to
measure what frozen transfer cost us) as part of the main study. Report H3a, the
frozen transfer result, and leave H3b unrun unless a specific finding demands it.

**Why.** H3b is self-defeating: measuring "the best VisA configuration" requires
sweeping configurations on VisA, which spends the one clean cross-dataset number
the project has. The plan already labels it post-hoc and disclosed, but the
honest move is stronger — don't run it by default. The question it answers
("how much did freezing cost?") is interesting but secondary, and the project's
credibility rests more on having one genuinely untouched test set than on
quantifying the gap. Honesty over impressiveness.

**Condition on any later run (author's amendment, 2026-12-22).** H3b **may be run
only after all main results are written up and committed, and only labelled as
post-hoc.** The write-up of the main results must already exist in the repository
history before the sweep starts, so the ordering is a matter of record and not of
assertion.

**Commits us to.** If H3b is ever run, it appears in a separate section labelled
*post-hoc, after the frozen evaluation*, with the date and commit of the frozen
run quoted alongside, so a reader can verify the ordering.

---

## ADR-008 — RQ4 contaminants come from synthetic corruption of train/good

**Status: Decided by Ali Ekram, 2026-12-22** (proposed by Claude, approved as written).

**Decision.** If optional RQ4 runs, contaminated support images are produced by
**synthetic corruption of `train/good` images** (cut-paste from *other*
`train/good` images, local blur, scratch synthesis), with **cross-category
`train/good` images** as a secondary sanity check.

**Why.** Of the three leakage-free sources in the plan, option 3 (a held-out
anomalous training split) is simply unavailable: MVTec AD's train split is
normal-only. That leaves synthetic corruption and cross-category insertion.
Synthetic corruption is the better primary because it produces a *subtle,
defect-like* contaminant, which is the realistic failure mode — an operator
including a slightly-off part. Cross-category insertion is a gross error and
makes a good upper-bound sanity check, but on its own it would overstate
robustness. Drawing from the test anomalous split is excluded outright: it reads
test data to build the model, breaching rule 2 of CLAUDE.md.

**Commits us to.** Stating in the report that synthetic defects are not real
defects, and that the degradation curve is therefore indicative rather than
calibrated. The corruption function and its seed are recorded per results file.

---

## ADR-007 — N = 30 support draws in stage 1, not 50

**Status: Decided by Ali Ekram, 2026-12-22** (proposed by Claude, approved as written).

**Decision.** Stage 1 uses **N = 30** draws per (category, k, strategy); stages
2–4 use 10. Do not raise stage 1 to 50 at the cost of the configuration sweeps.

**Why.** 30 draws already give a usable quartile estimate, and the headline
quantity in RQ1 is an interval and a variance component, not a precise mean —
going to 50 would narrow the confidence interval by roughly √(30/50) ≈ 0.77,
a modest gain. Against that, 50 draws in stage 1 would consume the budget that
stages 2–4 need to answer whether the *configuration* factors matter at all,
which is half the central question. Breadth across factors is worth more here
than precision within one cell. **Reconsider if** stage 1 comes back with
confidence intervals that straddle δ = 0.5 — in that case the extra draws buy a
decision rather than just a tighter number, and stage 1 should be extended
before the configuration sweeps are trusted.

**Commits us to.** Fixing N before running, reporting it, and not quietly adding
draws after seeing results — which would be optional stopping.

---

## ADR-006 — Practical threshold δ = 0.5 image-AUROC points

**Status: Decided by Ali Ekram, 2026-12-22** (proposed by Claude, approved as written).

**Decision.** A selection strategy counts as better than random only if a
bootstrap 95% CI excludes zero **and** the point estimate exceeds **δ = 0.5
image-AUROC points**. Fixed before any run.

**Why.** δ has to sit somewhere defensible between "detectable" and "worth
recommending". Two anchors come from AnomalyDINO's own Table 2: the 448-vs-672
resolution gap at 4 shots is **0.1** points, and the WinCLIP+ → AnomalyDINO-S gap
at 1 shot is **3.5**. A threshold of 0.5 means we will not recommend a strategy
on the strength of something smaller than the weakest published distinction,
while still being well under a headline-sized effect. Fixing it now is the point:
a threshold chosen after seeing results is not a threshold.

**Commits us to.** Reporting effects below δ as *not supported*, even where they
are statistically significant — and in particular accepting that H2b is expected
to fail this test.

---

## ADR-005 — MVTec LOCO and MVTec AD 2 are stretch-only

**Status: Decided by Ali Ekram, 2026-12-22** (proposed by Claude, approved as written).

**Decision.** The study uses **MVTec AD** (development, split into DEV and
HELD-OUT halves) and **VisA** (frozen transfer). MVTec LOCO AD and MVTec AD 2
are stretch goals, outside the critical path.

**Why.** Three reasons, in order of weight:

1. **Different metric.** LOCO's native metric is **sPRO**, not AUPRO or AUROC.
   Adding it means implementing and validating another metric, and papers that
   substitute AUPRO are not comparable — a trap the literature review already
   flags.
2. **Direct competitors.** Few-shot logical AD now has **ObjectCore** (WACV
   2026) and **PyramidCore** (MELECON 2026), both from the same group. Entering
   that sub-area as a side-quest invites an unfavourable comparison on a
   question this project is not built to answer.
3. **Feasibility.** Each extra dataset is another extraction pass, another
   category structure, and another set of conventions, against a 14-week
   calendar on Kaggle.

**Commits us to.** Not claiming anything about logical anomalies. If LOCO is run
in buffer time, it is reported as an exploratory appendix with sPRO, never folded
into the headline.

---

## ADR-004 — DEV/HELD-OUT difficulty skew accepted as pre-registered

**Status: Decided by Ali Ekram, 2026-12-22.**

**Decision.** The pre-registered MVTec category split
([research_plan.md §2.3](research_plan.md#23-within-mvtec-held-out-check)) stands
as derived. The resulting difficulty imbalance is accepted, reported per
category, and listed as a limitation.

**Why.** The split rule — alphabetical alternation within textures and within
objects — is a deterministic function of category names, so it cannot have been
chosen to flatter a result. It happens to put *capsule* (AnomalyDINO's own worked
failure case), *screw* and *transistor* in DEV, probably making DEV the harder
half. Rebalancing by difficulty would require consulting results to judge
difficulty, which is exactly the peeking that pre-registration exists to prevent.
Keeping a known, stated imbalance is more honest than a split tuned on
information we should not have used.

**Commits us to.** Reporting the DEV/HELD-OUT comparison **per category** as well
as in aggregate, so a reader can see where any difference comes from, and naming
the skew in the limitations section rather than only in this log.

---

## ADR-003 — The single frozen VisA evaluation is spent on RQ3

**Status: Decided by Ali Ekram, 2026-12-22.**

**Decision.** The one frozen, read-once VisA evaluation is spent on **RQ3,
configuration and strategy transfer**. If the learned adapter (stretch goal) is
ever built, it is evaluated on the **MVTec HELD-OUT half**. Any VisA number for
the adapter is labelled **post-hoc** and reported separately.

**Why.** VisA's value is that it is untouched, and that value is spent the first
time it is read. RQ3 is the question the project is built around, so it gets the
clean number. The adapter is a stretch goal that may not exist; reserving the
frozen evaluation for work that might not happen would risk wasting it entirely.
The MVTec held-out half is a genuine within-dataset held-out estimate and is the
right venue for a stretch result. See also [ADR-009](#adr-009--defer-the-h3b-post-hoc-visa-configuration-sweep).

**Commits us to.** Never presenting an adapter's VisA number as a held-out
result, and stating in the report exactly when VisA was read and at which commit.

---

## ADR-002 — Main contribution: empirical study plus a support-selection module

**Status: Decided by Ali Ekram, 2026-12-22.**

**Decision.** The project's main contribution is a **rigorous empirical study**
of support-set sensitivity and configuration transfer, together with a
**label-free support-selection module** as the proposed modification. The learned
few-shot adapter is a **stretch goal only**, outside the critical path.

**Why.** The literature review established that the observation, the idea and the
mechanism of diversity-based selection are all already published (AnomalyDINO's
own Appendix B.2; ResAD Appendix A.2; SuperAD; RareCLIP; SubtleDC). What is
genuinely missing is the like-for-like measurement. Framing the study as the
contribution, and the module as the engineering artefact that makes it possible,
matches what the work can actually support. Claiming a novel method would not
survive contact with that related work.

**Commits us to.** Describing the selection module throughout as a
**reimplementation and controlled comparison** of published strategies, never as
a new one; and writing up a negative or small result as the finding rather than
burying it. The novelty table in
[research_plan.md §8](research_plan.md#8-what-is-novel-and-what-is-not) is the
binding statement.

---

## ADR-001 — Nearest-neighbour search in PyTorch, not faiss

**Status: Decided, 2026-12-21.**

**Decision.** `faiss-cpu` is removed from `requirements.txt` and from the local
`.venv`. Nearest-neighbour search over the few-shot memory bank will be
implemented directly in PyTorch.

**Why.** On macOS, calling faiss search after `import torch` aborts the
interpreter:

```
OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
```

`torch`, `faiss-cpu` and `scikit-learn` each ship their own `libomp.dylib`, and
the faiss search path initialises a second copy. It reproduced on 15/15 runs,
and bisecting in a throwaway virtualenv showed it was present from the first
install, on both the current and the previous pinned versions — so no version
pin introduced it. The documented escape hatch, `KMP_DUPLICATE_LIB_OK=TRUE`, is
described by its own maintainers as unsafe and unsupported and as liable to
"silently produce incorrect results"; that is not acceptable for anything
feeding a reported number (rule 1 in [CLAUDE.md](../CLAUDE.md)).

Two things made removal the cheap option rather than a sacrifice:

- faiss is **not** preinstalled in the Kaggle image (measured, see
  [constraints-kaggle.txt](../constraints-kaggle.txt)), so it was a dependency
  we were adding to every notebook run, not one we were getting for free.
- A few-shot memory bank is small by construction. Exact search in PyTorch is
  expected to be fast enough, runs on the same device as the features with no
  host round-trip, and removes a native dependency from the install.

**What this commits us to.** When the search is written, it must:

1. be **exact** — no approximate or quantised index;
2. process queries **and** the memory bank in **chunks**, so peak memory is
   bounded rather than scaling with the product of the two sizes, on both GPU
   and CPU;
3. be **tested against `sklearn.neighbors.NearestNeighbors`** for identical
   results (distances and indices), not merely similar ones.

On point 3, a measured caveat found while validating this decision: a
`torch.cdist` + `torch.topk` search already reproduces
`NearestNeighbors(algorithm="brute")` **indices exactly** on random data, but
the **distances** agree only to ~1.5e-6, because the two compute the metric
differently in float32. "Identical" therefore has to mean exact index equality
plus distances within a float32 tolerance, or the comparison has to be done in
float64. The test should say which it is rather than paper over it.

Also verified while making this change: `torch` and `scikit-learn` coexist in
one process in both import orders, 15/15 runs, despite also shipping a
`libomp.dylib` each. Only faiss triggered the clash, so the comparison test is
safe to write.

If a future dataset makes exact search genuinely too slow, that is a new
decision to record here, with the measurement that forced it — not a quiet
swap back to an approximate index.
