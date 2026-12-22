# Research plan — one-page summary

*Written for readers and recruiters: a non-specialist-friendly overview of what
this project is, what is new about it, and how it is being run.*

> **Status: approved by project author (Ali Ekram), 2026-12-22.** Self-directed
> project. No experiments have been run yet — every figure below is a plan or an
> estimate, never a result.

**Author:** Ali Ekram · **Target completion:** 2027-03-30 (placeholder, may
change) · **Full plan:** [research_plan.md](research_plan.md) ·
**Literature review:** [literature_review.md](literature_review.md) ·
**Decisions:** [decisions.md](decisions.md)

---

## The question

> **How much of reported few-shot anomaly detection performance comes from
> support-set choice and configuration rather than from the method, and do
> configurations chosen on MVTec AD transfer unchanged to VisA?**

In few-shot anomaly detection, a detector is given only *k* normal reference
images (k = 1, 2, 4, 8) and must flag defects in everything it sees afterwards.
Published papers typically report results averaged over **one to three** runs.

## Why it matters

The strongest recent method in this space, AnomalyDINO (WACV 2025), reports its
three runs using the *first k, second k and third k* training images — not random
draws (its Section 4, footnote 4, p. 6). Its own appendix states that results
"crucially depend on the chosen reference image(s)" and names *Capsule*,
*Cashew* and *PCB4* as high-variance cases (App. A p. 12, App. B.2 p. 14).

So the field knows support choice matters, but reports it with three runs — while
the margins between competing methods can be as small as **0.1 AUROC points**
(AnomalyDINO's own 448-vs-672 resolution comparison at 4 shots). If
support-draw spread is larger than that, then some published rankings may be
reporting noise. **Nobody has measured this directly.** That is the gap.

## What is novel — and what is not

**Not novel, and we will not claim it.** That support choice matters
(AnomalyDINO's own observation); that cluster-based selection is a sensible
alternative to random (ResAD, NeurIPS 2024 spotlight, App. A.2 — proposed but not
evaluated); greedy coreset selection over DINOv2 features (SuperAD — already
implemented); comparing random vs K-means vs coreset (RareCLIP, ICCV 2025 — in a
different, zero-shot setting); that diversity selection lowers variance
(SubtleDC, CVPR 2026 workshop).

**Novel, stated conservatively.** (1) A like-for-like comparison of the three
selection strategies under **one identical pipeline** over **30 draws** instead of
1–3. (2) A **variance decomposition** that puts support-draw noise next to the
configuration effects it competes with, and asks whether three-run reporting
supports its own conclusions. (3) A **frozen cross-dataset transfer test** of a
selection strategy — chosen on MVTec AD, applied unchanged to VisA, scored once.

**Honest framing:** this is a measurement study, not a new method. The likely
headline is *"support choice matters about as much as the literature says,
selection mainly tightens variance rather than raising the mean, and the field's
three-run protocol is thinner than the margins it reports."* That is a
defensible workshop-level contribution and should not be oversold.

## Datasets and protocol, briefly

**MVTec AD** is the development dataset and **VisA** is the frozen transfer test.
Choosing a configuration requires measuring performance, measuring performance
requires defect labels, and MVTec AD's training split contains only normal
images — so configuration selection *necessarily* reads MVTec test labels. Rather
than disguise that, the plan declares it and contains it with three tiers:

| Tier | Scope | Claim it supports |
|---|---|---|
| **Development** | MVTec AD, 8 categories | Analysis and configuration choice. No held-out claim |
| **Held-out** | MVTec AD, 7 other categories | Generalises to unseen *categories* |
| **Frozen transfer** | VisA, 12 categories | Generalises to an unseen *dataset* |

The MVTec category split is **pre-registered now** by a deterministic rule
(alphabetical alternation within textures and within objects), so it cannot be
chosen to flatter a result. VisA is read **exactly once**, after the
configuration is committed and hashed. Every support set is sampled only from
normal training images, with its seed and chosen filenames saved to disk.

A pre-registered statistical plan fixes the decision rule in advance: a strategy
counts as better only if a bootstrap confidence interval excludes zero **and** the
gain exceeds **0.5 AUROC points**. We have recorded in advance that we *expect*
the mean improvement to fall below that threshold.

## Deliverables

Patch-kNN baselines on DINOv2 and WideResNet-50 · a support-selection module
(the proposed modification) · the sensitivity and selection study · the
within-MVTec held-out check · the frozen VisA transfer result · anomaly heatmaps
including deliberate worst-case failures · a FastAPI scoring service · a
Streamlit demo with a "resample support set" control that makes the variance
visible · a Docker image reproducing the CPU smoke test · README and final
report, with every number generated from a results file rather than typed by
hand.

## Timeline

**Target completion: 2027-03-30** (placeholder, may change). That is exactly 14
weeks from the 2026-12-22 start, so the plan fits without compression. The last
two weeks are buffer.

| Week | Dates (2026–27) | Work | Output |
|---|---|---|---|
| 1 | Dec 22 – Dec 28 | Environment, dataset ingest, feature extraction and caching | Cached features, measured timings |
| 2 | Dec 29 – Jan 4 | Patch-kNN baseline; exact-kNN verified against scikit-learn; CPU smoke test | Baseline (D1) |
| 3 | Jan 5 – Jan 11 | Selection module (random first); **Stage 1 pilot** — 3 categories, 10 draws | **First real numbers** |
| 4 | Jan 12 – Jan 18 | **Stage 1 full** — 8 development categories, 3 strategies, 30 draws | **Core sensitivity + selection result banked** |
| 5 | Jan 19 – Jan 25 | Stage 1 analysis: distributions, variance decomposition, bootstrap intervals | Headline sensitivity figure |
| 6 | Jan 26 – Feb 1 | Stage 2: backbones (ViT-B/14, WideResNet-50) | Vision-transformer vs CNN comparison |
| 7 | Feb 2 – Feb 8 | Stages 3–4: input resolution and masking | Configuration factors settled |
| 8 | Feb 9 – Feb 15 | **Stage 4b**: the 7 held-out MVTec categories, scored once | **Within-dataset held-out result** |
| 9 | Feb 16 – Feb 22 | Freeze configuration, commit and hash; **Stage 5**: VisA, scored once | **Cross-dataset transfer result** |
| 10 | Feb 23 – Mar 1 | Heatmaps, FastAPI service, Streamlit demo, Docker | Demo deliverables |
| 11 | Mar 2 – Mar 8 | README; report draft; all figures regenerated from `results/` | Full draft |
| 12 | Mar 9 – Mar 15 | Report finalised; reproducibility pass from a clean clone | Submission candidate |
| 13 | Mar 16 – Mar 22 | **Buffer** | — |
| 14 | Mar 23 – Mar 29 | **Buffer** | — |

**Stage 1 is deliberately week 4**, so a usable, self-contained result exists
nine weeks before the deadline. If everything after it fails, RQ1 alone is a
complete and reportable finding.

**Stretch goals are off the critical path** and run only if buffer is unused:
contaminated support sets (RQ4), a lightweight learned adapter, and MVTec LOCO /
MVTec AD 2. None is required for the main contribution, and each would be dropped
rather than run underpowered.

## Decisions on record

This is a self-directed project, so the design questions are settled and logged
in [decisions.md](decisions.md) rather than left open:

- **The contribution is the study, not a new method** — a rigorous empirical
  measurement, plus a label-free support-selection module as the engineering
  artefact that makes it possible. A learned adapter is a stretch goal only.
- **The one frozen VisA evaluation is spent on the transfer question.** If an
  adapter is ever built, it is judged on the held-out MVTec categories; any VisA
  figure for it is labelled post-hoc.
- **The development/held-out category split stands as pre-registered**, including
  the fact that it probably makes the development half the harder one.
  Rebalancing would require looking at results first, which is the exact thing
  pre-registration prevents, so the imbalance is reported per category and
  recorded as a limitation.
- **Scope is MVTec AD and VisA.** MVTec LOCO and MVTec AD 2 are stretch-only:
  LOCO needs a different metric (sPRO) and has two 2026 papers as direct
  competitors in a question this project is not built to answer.
- **Thresholds and sample sizes are fixed before running** — 0.5 AUROC points as
  the "worth recommending" bar, 30 support draws in the core stage — so neither
  can be moved later to make a result look better.

Five of these were drafted as proposals under the project's own rules and are
flagged in the log as awaiting a final review pass.

## What would make this project fail honestly

Worth stating, because a plan that cannot fail is not a plan. The most likely
disappointing outcome is that support-set choice turns out to matter roughly as
much as the literature already says, and that smarter selection mainly tightens
variance rather than raising the average. That result is *expected* and has been
written down in advance so it cannot be quietly reframed as a success. It would
still answer the central question — and the finding that the field's three-run
protocol is thinner than the margins it reports would stand on its own.
