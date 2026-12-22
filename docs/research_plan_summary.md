# Research plan — one-page summary

> **DRAFT — pending supervisor approval.** No experiments have been run. Every
> figure below is a plan or an estimate, never a result.

**Student:** Ali Ekram · **Drafted:** 2026-12-22 · **Full plan:**
[research_plan.md](research_plan.md) · **Literature review:**
[literature_review.md](literature_review.md)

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

**Deadline: `<TO BE CONFIRMED>`** — Ali, please tell me the date and I will
convert the relative weeks below into absolute ones. The plan is 14 weeks of
work counted backwards from the deadline, with the last two left as buffer.

| Week | Weeks to deadline | Work | Output |
|---|---|---|---|
| 1 | D−13 | Environment, dataset ingest, feature extraction and caching | Cached features, measured timings |
| 2 | D−12 | Patch-kNN baseline; exact-kNN verified against sklearn; CPU smoke test | **D1 baseline** |
| 3 | D−11 | Selection module (random first); **Stage 1 pilot** — 3 categories, 10 draws | **First real numbers** |
| 4 | D−10 | **Stage 1 full** — 8 DEV categories, 3 strategies, 30 draws | **RQ1 + RQ2 core result banked** |
| 5 | D−9 | Stage 1 analysis: distributions, variance decomposition, bootstrap CIs | Headline sensitivity figure |
| 6 | D−8 | Stage 2: backbones (ViT-B/14, WideResNet-50) | RQ1c, ViT vs CNN |
| 7 | D−7 | Stages 3–4: resolution and masking | Configuration factors settled |
| 8 | D−6 | **Stage 4b**: held-out 7 MVTec categories, scored once | **Within-MVTec held-out result** |
| 9 | D−5 | Freeze configuration, commit and hash; **Stage 5**: VisA, scored once | **RQ3 frozen transfer result** |
| 10 | D−4 | Heatmaps, FastAPI, Streamlit, Docker | Demo deliverables |
| 11 | D−3 | README; report draft; all figures regenerated from `results/` | Full draft |
| 12 | D−2 | Report finalised; reproducibility pass from a clean clone | Submission candidate |
| 13 | D−1 | **Buffer** | — |
| 14 | D−0 | **Buffer / submission** | — |

**Stage 1 is deliberately week 4**, so a usable, self-contained result exists
nine weeks before the deadline. If everything after it fails, RQ1 alone is a
complete and reportable finding.

**Stretch goals are off the critical path** and run only if buffer is unused:
contaminated support sets (RQ4), a lightweight learned adapter, and MVTec LOCO /
MVTec AD 2. None is required for the main contribution, and each would be dropped
rather than run underpowered.

## Five questions for you

1. **Is a measurement study acceptable as the main contribution, or is a novel
   method required?** This is the decision that most changes the plan.
2. Is spending the single frozen VisA evaluation on the transfer question the
   right call, versus saving it for the learned-adapter stretch goal?
3. Should MVTec LOCO and MVTec AD 2 stay stretch-only? My view: yes — LOCO needs
   a different metric (sPRO) and brings two 2026 papers as direct competitors.
4. Is 0.5 AUROC points the right "practically meaningful" threshold?
5. Is 30 support draws defensible to a reviewer, or should the core stage target
   50 at the cost of the configuration sweeps?

**A sixth, if you have time:** the pre-registered category split puts *capsule*,
*screw* and *transistor* — all known to be difficult — in the development half,
so that half is probably harder than the held-out half. Rebalancing would mean
looking at results first, which defeats the pre-registration, so the plan accepts
the imbalance and states it. Happy to revisit if you disagree.
