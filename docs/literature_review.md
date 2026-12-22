# Literature review — few-shot industrial anomaly detection with DINOv2

**Status:** Phase 1a. Desk research only. No experiments have been run for this
project, and **no number in this document is ours**.

Every figure quoted here comes from somebody else's paper and lives in
[Reported results](#reported-results-from-the-papers-not-ours), with its source
table named. Our own results, when they exist, will live in `results/` and be
traceable to a config, a seed, and a commit, per rule 1 of
[CLAUDE.md](../CLAUDE.md). The two must never be mixed.

Last updated: 2026-12-22. (2026-12-22: added the reference-selection
sub-thread in §2.1 after related work was pointed out; candidate A re-scoped
accordingly and the AnomalyDINO protocol claim given an exact page citation.)

---

## How papers here were verified

Each entry was checked against the arXiv API (`export.arxiv.org`), a venue page
(CVF Open Access, Crossref/DOI), or the official repository. For each I
confirmed the **title, author list, and identifier** as the source states them —
not as a search engine summarised them. This mattered: a search result offered
"One Dinomaly2 Detect Them All: A Unified Framework for Full-Spectrum
Unsupervised Anomaly Detection", but the arXiv record gives the title as
"Dinomaly2: A Unified Framework for Unsupervised Image Anomaly Detection". The
API wins.

Where a venue is widely known but was **not stated** in any source I checked, it
is marked *(venue unconfirmed)* rather than asserted. Anything I could not
verify at all is in [Unverified](#unverified) and is **not cited** above it.

Search engines also returned items with plausible-looking 2026 arXiv IDs. Each
was resolved against the API before use; all of the 2026 IDs cited below
returned real records. Treat that as a reminder, not a formality.

---

## 1. Full-shot foundations

These assume a large set of normal training images. They matter because the
few-shot literature is largely built by starving them of data, and because
PatchCore's patch-level nearest-neighbour design is the direct ancestor of what
this project builds.

**SPADE** — Cohen & Hoshen, 2020, [arXiv:2005.02357](https://arxiv.org/abs/2005.02357).
Scores a test patch by distance to corresponding patches in the nearest normal
training images, using multi-level pretrained features. Establishes the
"deep nearest neighbour on frozen features" pattern. *(venue unconfirmed;
arXiv preprint record only.)*

**PaDiM** — Defard, Setkov, Loesch & Audigier, ICPR 2020 Workshop on Industrial
Machine Learning, [arXiv:2011.08785](https://arxiv.org/abs/2011.08785).
Fits a per-patch-position multivariate Gaussian to frozen features and scores by
Mahalanobis distance. Cheap at test time, but ties every patch to a fixed spatial
position, which assumes aligned objects.

**PatchCore** — Roth, Pemula, Zepeda, Schölkopf, Brox & Gehler, CVPR 2022,
[arXiv:2106.08265](https://arxiv.org/abs/2106.08265).
The reference point for this project. Builds a memory bank of locally-aggregated
mid-level patch features from normal images, reduces it by greedy coreset
subsampling, and scores by nearest-neighbour distance. The coreset step is what
makes memory banks tractable; it is also the knob that few-shot work mostly
discards, because with k≤8 images there is little to subsample.

**SimpleNet** — Liu, Zhou, Xu & Wang, CVPR 2023,
[arXiv:2303.15140](https://arxiv.org/abs/2303.15140).
Projects frozen features, synthesises anomalies by adding Gaussian noise in
feature space, and trains a discriminator. Needs training, so it is a weaker fit
for the few-shot regime, but it is the standard "synthetic negatives" baseline.

**EfficientAD** — Batzner, Heckler & König, WACV 2024 (Oral), pp. 128–138,
[arXiv:2303.14535](https://arxiv.org/abs/2303.14535).
Student–teacher distillation plus an autoencoder branch, engineered for
millisecond latency. Relevant for two reasons: it is the throughput bar any
deployment story is measured against, and its autoencoder branch is one of the
few full-shot methods that addresses logical as well as structural anomalies.

**UniAD** — You, Cui, Shen, Yang, Lu, Zheng et al., NeurIPS 2022,
[arXiv:2206.03687](https://arxiv.org/abs/2206.03687).
One model for all categories at once, rather than one model per category. The
multi-class setting is a different axis of generality from few-shot, and is worth
keeping distinct: "one model, many categories" is not "few images per category".

---

## 2. Few-shot methods

**RegAD** — Huang, Guan, Jiang, Zhang, Spratling & Wang, ECCV 2022 (Oral),
[arXiv:2207.07361](https://arxiv.org/abs/2207.07361).
Learns category-agnostic feature registration across categories, then adapts to a
new category from a few normal images with no per-category retraining. Introduced
the leave-one-category-out style of few-shot evaluation that much later work uses.

**GraphCore** — Xie, Wang, Liu, Zheng & Jin,
[arXiv:2301.12082](https://arxiv.org/abs/2301.12082).
Uses rotation-invariant graph features in a visual-isometric-invariant memory
bank to cut the number of normal images needed. *(venue unconfirmed — the arXiv
record states no venue and I did not find an authoritative venue page.)*

**WinCLIP / WinCLIP+** — Jeong, Zou, Kim, Zhang, Ravichandran & Dabeer,
CVPR 2023, [arXiv:2303.14814](https://arxiv.org/abs/2303.14814).
Window-based CLIP scoring with hand-designed text prompts; WinCLIP+ adds a
few-shot visual memory. The paper that made language-guided few-shot AD the thing
to beat, and the baseline AnomalyDINO targets directly.

**PromptAD** — Li, Zhang, Tan, Chen, Qu, Xie et al., CVPR 2024,
[arXiv:2404.05231](https://arxiv.org/abs/2404.05231).
Learns prompts from normal samples only, constructing negative prompts to give
contrastive signal without any anomalous examples.

**InCTRL** — Zhu & Pang, CVPR 2024,
[arXiv:2403.06495](https://arxiv.org/abs/2403.06495).
In-context residual learning: a single generalist detector scores a query by
residuals against few-shot normal prompts, aiming to work across datasets without
per-dataset tuning. The closest prior work to a "generalist" framing.

**CAReg** — Huang, Guan, Jiang, Zhang, Spratling, Wang et al., TNNLS 2024,
[arXiv:2406.08810](https://arxiv.org/abs/2406.08810).
Category-agnostic registration, extending the RegAD line. Notable for this
project because it explicitly claims to *reduce the performance variance caused
by different support sets* — the only verified paper found that targets support
variance as an outcome, though it does so by changing the method, not by
characterising which images to pick.

**AnomalyDINO** — Damm, Laszkiewicz, Lederer & Fischer, WACV 2025 (Oral),
[arXiv:2405.14529](https://arxiv.org/abs/2405.14529).
**The direct baseline for this project.** Treated in detail in
[§6](#6-what-anomalydino-already-establishes).

**VisionAD / "Search is All You Need"** — Wang, Guo, Gao, Wang, Xiong, Hu et al.,
[arXiv:2504.11895](https://arxiv.org/abs/2504.11895).
A search-based few-shot framework. Selects support images **randomly**, then
expands the support set with view transformations applied identically to query
and support. Carries a protocol critique worth taking seriously (p. 12): it
argues that *k*-shot should count **samples, not images**, and that future work
should collect several distinct views per sample — i.e. that "4-shot" is
ambiguous across papers.

**RadioCore** — Ali, Iqbal, Khan & Abdulrahman, **CVPR 2026 Workshop**
(4th Workshop on Vision Based Industrial Inspection),
[CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/papers/Ali_RadioCore_Few-Shot_Industrial_Anomaly_Segmentation_with_Multi-Scale_Radio_ViT_Features_CVPRW_2026_paper.pdf).
Training-free patch-based few-shot segmentation on multi-scale features from an
agglomerative vision foundation model; 1/2/4-shot on MVTec-AD and VisA, with
**random** reference sampling over three runs, mean and std reported. Note this
is a workshop paper, not CVPR main conference.

**PADFormer** — Wang, Qian, Yu, Lu, Wang, Zhang et al., **ECCV 2026 (Oral)**,
[arXiv:2608.04210](https://arxiv.org/abs/2608.04210).
Pose-agnostic AD from sparse views. Includes a reference-selection analysis
comparing best / random / worst neighbour choices.

### 2.1 Reference-set selection — a distinct, already-active sub-thread

**This sub-thread is the reason candidate gap A had to be re-scoped
([candidate A](#candidate-a-re-scoped--a-controlled-study-of-support-set-sensitivity-and-selection)).**
Neither "which support images you pick matters" nor "pick them by diversity
instead of at random" is an open observation. Both are in the literature, and
the following entries were read to establish exactly how far they go.

**ResAD** — Yao, Chen, Gao, Zhai & Zhang, **NeurIPS 2024 (Spotlight)**,
[arXiv:2410.20047](https://arxiv.org/abs/2410.20047).
Main paper uses few-shot references that are "randomly selected and then fixed",
and explicitly forward-references its own discussion of the problem.
**Appendix A.2, "Discussion on Few-Shot Normal Sample Selection Strategy"
(pp. 14–15)** states that random, fixed selection "will raise concerns about
whether random selection is reasonable and whether it may lead to insufficient
representation", and proposes as "a feasible method" clustering all available
normal samples (e.g. **KMeans**), distributing the budget evenly across
clusters, and preferring samples closest to each centre. It also notes that for
large reference sets PatchCore-style coreset selection is more efficient and
representative. Appendix (p. 17, Table 8) additionally reports two further
random groups of 4-shot references to show robustness. **So: the KMeans idea is
proposed here, as a suggestion, not implemented or evaluated.**

**SuperAD** — Zhang, Chen, Cheng, Wu, Sun, Han et al., CVPR 2025 VAND 3.0
Workshop Challenge Track 1, [arXiv:2505.19750](https://arxiv.org/abs/2505.19750).
**Implements the thing.** Builds a memory bank of 16 normal reference images by
extracting **DINOv2 CLS-token representations of all training images** and
applying "the same greedy coreset selection method as used in PatchCore" to them
(p. 3). Its analysis section (p. 5) states plainly that with randomly selected
images "many normal regions are incorrectly identified as anomalies due to the
lack of sufficiently similar patterns in the memory bank", and proposes "greedy
coreset selection strategy rather than random sampling" to increase diversity
and reduce false positives. **So: DINOv2-CLS + greedy coreset reference
selection already exists.** What it does not contain is a controlled comparison
against random at matched small k over many draws — it is a 7-page challenge
report, fixes 16 references, and reports no selection ablation.

**RareCLIP** — He, Cao, Peng & Xie, **ICCV 2025**, pp. 24478–24487,
[CVF Open Access](https://openaccess.thecvf.com/content/ICCV2025/html/He_RareCLIP_Rarity-aware_Online_Zero-shot_Industrial_Anomaly_Detection_ICCV_2025_paper.html),
code at [github.com/hjf02/RareCLIP](https://github.com/hjf02/RareCLIP).
Proposes Sequential Coreset Sampling and **compares it against Random Sampling,
K-means Clustering Sampling and Greedy Coreset Sampling**. This is the closest
existing head-to-head of exactly the strategies in RQ2. The setting differs
importantly: RareCLIP is **online zero-shot**, and the sampling reduces an
accumulating memory bank of *patch features* rather than choosing *which
labelled normal images* form a few-shot support set. The comparison is therefore
suggestive for us but not substitutable.

**SubtleDC** — Shinde, **CVPR 2026 Workshop** (SVC),
[CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026W/SVC/html/Shinde_SubtleDC_Drift-Guided_Coreset_Selection_for_Robust_Few-Shot_Industrial_Anomaly_Detection_CVPRW_2026_paper.html).
Drift-guided coreset selection for few-shot memory banks under post-training
quantization. Measures quantization drift by patch-level cosine similarity and
uses a Drift Score to choose **how many** normal images to use. Evaluated on
MVTec AD (15 categories) and VisA (12 categories) with **ResNet-18 and
EfficientNet-B0** under FP32/INT8/NF4 across three seeds, and reports
"notably lower variance than random selection". **This is the closest published
claim to RQ1's variance result** — but on CNN backbones, with a
quantization-specific criterion, and aimed at support-set *size* rather than
membership.

**Geometry over Density** — Li, Qin, Li, Peris, Bauer, Zimmermann et al.,
[arXiv:2605.03410](https://arxiv.org/abs/2605.03410).
Few-shot **cross-domain OOD detection**, not industrial AD — but it runs the
coreset ablation we would run, reporting roughly +1.00% average AUROC for
Facility Location selection over a random baseline at 86.83%. A useful prior on
effect size: **small**. Worth citing as a reason to expect a modest result.

**Sequential PatchCore** — Mao, Fulir, Garth & Gospodnetić,
[arXiv:2501.09579](https://arxiv.org/abs/2501.09579).
Coreset construction for surface inspection with synthetic impurities; relevant
to memory-bank construction cost rather than to reference-image choice.

---

## 3. Zero-shot and training-free

**APRIL-GAN (VAND)** — Chen, Han & Zhang, CVPR 2023 VAND workshop challenge
(1st place zero-shot, 4th place few-shot),
[arXiv:2305.17382](https://arxiv.org/abs/2305.17382).
Adds linear projections mapping CLIP image features into the text space, trained
on an auxiliary dataset. The workhorse zero-/few-shot baseline in later tables.

**AnomalyCLIP** — Zhou, Pang, Tian, He & Chen, ICLR 2024,
[arXiv:2310.18961](https://arxiv.org/abs/2310.18961).
Learns object-agnostic text prompts, so prompts describe normality/abnormality in
general rather than naming the object. Directly relevant to cross-category
generalisation: it argues object identity is the wrong thing to condition on.

**MuSc** — Li, Huang, Xue & Zhou, ICLR 2024,
[arXiv:2401.16753](https://arxiv.org/abs/2401.16753).
Scores unlabelled test images against *each other*, exploiting that normal
patches find good matches across the test set while anomalous ones do not. This
is **batched zero-shot** — it requires the whole unlabelled test set at once.
Important boundary: under our rules this touches the test set, so MuSc-style
transduction is **not** a protocol we can adopt without breaking rule 2 of
CLAUDE.md. Cite it, do not imitate it.

**AdaCLIP** — Cao, Zhang, Frittoli, Cheng, Shen & Boracchi, ECCV 2024,
[doi:10.1007/978-3-031-72761-0_4](https://doi.org/10.1007/978-3-031-72761-0_4),
[arXiv:2407.15795](https://arxiv.org/abs/2407.15795).
Hybrid static and query-dependent learnable prompts, trained on auxiliary
annotated AD data and applied zero-shot to new datasets.

**Crane** — Salehi, Salehi, Hosseini, Snoek, Yamada & Sabokrou, BMVC 2026,
[arXiv:2504.11055](https://arxiv.org/abs/2504.11055).
Context-guided prompt learning with attention refinement for zero-shot AD.

---

## 4. Backbones

**DINOv2** — Oquab, Darcet, Moutakanni, Vo, Szafraniec, Khalidov et al. (26
authors), [arXiv:2304.07193](https://arxiv.org/abs/2304.07193).
Self-supervised features that work without fine-tuning; patch tokens carry dense
semantic and part-level structure, which is exactly what patch-level AD consumes.
**Licence: Apache 2.0** (verified in the
[official repository](https://github.com/facebookresearch/dinov2/blob/main/LICENSE)).
AnomalyDINO itself notes the Apache 2.0 terms. *(TMLR venue unconfirmed from the
sources checked.)*

**Vision Transformers Need Registers** — Darcet, Oquab, Mairal & Bojanowski,
[arXiv:2309.16588](https://arxiv.org/abs/2309.16588).
Identifies high-norm artefact tokens in ViT feature maps and removes them by
adding dedicated register tokens, giving cleaner dense feature maps. Directly
relevant: artefact patches are false-positive generators for a nearest-neighbour
scorer, and register checkpoints are a drop-in swap worth ablating.
*(ICLR 2024 venue unconfirmed from the sources checked.)*

**DINOv3** — Siméoni, Vo, Seitzer, Baldassarre, Oquab, Jose et al. (26 authors),
2025-08-13, [arXiv:2508.10104](https://arxiv.org/abs/2508.10104).

*Licence — checked directly, because this one has a real catch.* DINOv3 is **not**
Apache 2.0. It ships under a custom **DINOv3 License** (last updated
2025-08-19, read from
[LICENSE.md](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)).
Verified terms that affect us:

- Grant is "non-exclusive, worldwide, non-transferable and royalty-free" — so
  research use is permitted, and no fee is involved.
- §1(b)(i): redistributing the materials or derivatives requires passing on a
  copy of the Agreement. Relevant if we ever vendored weights into this repo —
  we will not.
- **§1(b)(ii): publishing research results obtained using DINOv3 requires
  acknowledging the use of DINO Materials in the publication.** Cheap, but it is
  a real obligation on the report.
- §1(b)(v): prohibited end uses include military or warfare purposes, nuclear
  applications, espionage, and weapons; use must comply with trade controls.
- Access is gated behind an approval request, so a reader cannot reproduce a
  DINOv3 result by cloning our repo and running a script.

*Practicality on a T4 — facts, then judgement.* The released checkpoints
(verified from the repo README) are ViT-S/16, ViT-S+/16, ViT-B/16, ViT-L/16 and
ViT-H+/16 (all distilled), ViT-7B/16, and ConvNeXt Tiny/Small/Base/Large.
**Judgement, not a measured result:** the distilled ViT-S/S+/B variants should
run comfortably for frozen inference in 16 GB, ViT-L is plausible at modest
resolution, and ViT-7B/16 is out of reach on a T4 — a 7B-parameter backbone needs
roughly 14 GB for weights in fp16 before any activations, leaving nothing for
patch feature maps at AD resolutions. We have measured none of this.

**Recommendation for this project:** stay on **DINOv2** as the primary backbone.
Apache 2.0 and ungated access mean a public GitHub repo is reproducible by anyone
who clones it, which matters for a placement portfolio. DINOv3 is worth a
*secondary* comparison only, with the acknowledgement clause honoured and the
gating limitation stated plainly in the report.

---

## 5. Logical anomalies

Structural anomalies are dents and scratches. **Logical** anomalies violate a
constraint — wrong count, wrong ordering, wrong combination — while every local
patch looks perfectly normal. This is the known blind spot of patch-level
nearest-neighbour scoring, since a correct part in the wrong place still matches
a correct part.

**MVTec LOCO AD (dataset)** — Bergmann, Batzner, Fauser, Sattlegger & Steger,
*International Journal of Computer Vision* 130, pp. 947–969, 2022,
[doi:10.1007/s11263-022-01578-9](https://doi.org/10.1007/s11263-022-01578-9).
Verified via Crossref. Introduces the benchmark and the GCAD method, and the sPRO
metric. Note the metric trap: LOCO's own metric is **sPRO**, and several recent
papers report AUPRO or plain AUROC instead, which are not comparable.

**PSAD** — Kim, An, Chikontwe, Kang et al., AAAI 2024,
[arXiv:2312.13783](https://arxiv.org/abs/2312.13783).
Uses few-shot part segmentation to expose compositional structure, then reasons
over part histograms. Shows that explicit part/count representations are what
logical anomalies need.

**SINBAD / Set Features** — Cohen, Tzachor & Hoshen,
[arXiv:2311.14773](https://arxiv.org/abs/2311.14773).
Models an image as a *set* of elements and detects anomalies from set-level
statistics rather than per-patch distances — the cleanest statement of why
patch-NN misses logical faults. *(The arXiv record notes substantial text
overlap with arXiv:2302.12245; venue unconfirmed.)*

**LogicAD** — Jin, Feng, Mou, Decker, Lakemeyer, Simons et al., AAAI 2025,
[arXiv:2501.01767](https://arxiv.org/abs/2501.01767).
Extracts text features with a VLM to produce explainable logical AD.

**LogSAD** — Zhang, Wang, Jin & Huang, CVPR 2025,
[arXiv:2503.18325](https://arxiv.org/abs/2503.18325).
Training-free logical + structural AD using vision and language foundation
models.

**LogicQA** — Kwon, Moon, Oh & Yoon, ACL 2025 (Industry Track),
[arXiv:2503.20252](https://arxiv.org/abs/2503.20252).
Generates questions with a VLM and reasons over the answers.

**ObjectCore** — Fučka, Zavrtanik & Skočaj, **WACV 2026**,
[CVF Open Access](https://openaccess.thecvf.com/content/WACV2026/papers/Fucka_ObjectCore_-_Efficient_Few-shot_Logical_Anomaly_Detection_using_Object_Representations_WACV_2026_paper.pdf).
**Read this before proposing anything on few-shot logical AD.** It addresses
exactly the combined task — few-shot *logical* anomaly detection — modelling
composition as a collection of object representations and matching test and
reference images by bipartite matching, with no category-specific information. It
reports 1/2/4-shot results on MVTec LOCO, CAD-SD, MVTec AD and VisA. Its
existence substantially closes the most obvious gap in this area.

**SGDB** — Ji, Lu, Luo, Wan, Chen & Zhong,
[arXiv:2610.34897](https://arxiv.org/abs/2610.34897) (preprint).
Semantic–geometric decoupling with evidence binding.

**Robust Logical AD under Capture Shifts** — Efe & Temizel,
[arXiv:2610.18295](https://arxiv.org/abs/2610.18295) (preprint).
Studies logical AD under capture-condition shift using synthetic anomalies.

---

## 6. What AnomalyDINO already establishes

Stated plainly so this project never claims any of it as new.

AnomalyDINO (Damm et al., WACV 2025 Oral, [arXiv:2405.14529](https://arxiv.org/abs/2405.14529))
establishes:

1. **Vision-only features are sufficient.** A frozen DINOv2 backbone with
   patch-level deep nearest-neighbour scoring matches and often beats
   multimodal (CLIP-based) few-shot methods. "DINOv2 features are good for
   few-shot AD" is **settled**, not a contribution available to us.
2. **Training-free works.** No fine-tuning, no meta-learning, no auxiliary AD
   dataset — so the "no extra data" angle is also taken.
3. **The headline numbers**, including one-shot MVTec-AD detection AUROC rising
   from 93.1% to 96.6% (see the results table below).
4. **Resolution matters and has a sweet spot.** The paper reports 448 as the
   best performance/latency trade-off, with higher AUROC available at larger
   resolutions, and quotes roughly 60 ms per image for AnomalyDINO-S at 448.
5. **A masking + rotation-augmentation recipe**, including PCA-threshold
   masking of the object, an 'agnostic' setting (reference samples always
   augmented with rotations) versus an 'informed' setting, and a documented
   failure mode where PCA masking breaks on close-up shots where the object
   covers more than about half the patches.

6. **That support-set choice matters at all.** This is AnomalyDINO's own
   observation, not an opening we found. See below — it is why candidate A had
   to be re-scoped.

**The protocol detail that matters most — exact citation.** The three runs
behind every "± std" are **not random seeds**. In
[arXiv:2405.14529v3](https://arxiv.org/abs/2405.14529), **Section 4
("Experiments"), "Evaluation Metrics" paragraph, footnote 4, on page 6**, the
authors state that the randomness stems from the choice of reference samples
X_ref, and that for straightforward reproducibility they simply set X_ref to the
first k, second k and third k train samples for the three different runs
respectively. *(Verified by text extraction from the v3 PDF; the same sentence
appears in the arXiv HTML as `footnote4` inside section `S4`.)*

So the reported variance reflects three fixed, adjacent slices of the training
split rather than the spread over arbitrary support sets. That is a defensible
engineering choice, honestly documented — but it is not an estimate of
support-set sensitivity.

**And the paper already says support choice matters.** Two places, both verified
by text extraction from the v3 PDF:

- **Appendix A ("Detailed experimental results"), page 12**: in the few-shot
  regime — and, they note, not for a sufficiently populated memory bank — the
  results crucially depend on the chosen reference image(s). The text names the
  evidence: high variances predominantly in the 1- and 2-shot settings for
  category *Capsule* in MVTec-AD and *Cashew* and *PCB4* in VisA.
- **Appendix B.2, "The importance of informative reference samples", page 14**:
  a qualitative failure-case analysis. If the reference sample does not resemble
  all concepts of normality, the memory bank fails to capture the nominal
  distribution — their worked example is *Capsule*, where a reference rotated so
  the imprinted text is hidden causes the text on a normal test sample to be
  flagged as anomalous. They note the effect is specific to the few-shot setting
  and that variance falls notably as references are added.

**Consequence for this project, stated plainly.** "Support-set choice matters in
few-shot AD" is **established by the baseline itself**. We cannot present it as
a finding. What Appendix B.2 provides is a *qualitative failure case over three
deterministic slices*; what it does not provide is a quantitative distribution
over many draws, a comparison between selection strategies, or any statement
about whether the variance is large relative to the margins that separate
published methods. That residue — and only that residue — is what candidate A
can address.

Also now established, and worth not re-deriving:

**SubspaceAD** — Lendering, Akdag & Bondarev, **CVPR 2026**,
[arXiv:2602.23013](https://arxiv.org/abs/2602.23013) — training-free few-shot AD
that models frozen features with **subspaces (PCA) instead of a memory bank**,
reporting state-of-the-art across one- and few-shot settings. Note the arXiv
comment states the version was revised with *corrected AU-PRO evaluation and
recomputed metrics* — a useful caution about trusting first-version numbers.
**LocalSubspaceAD** — Pröll & Hegenbart,
[arXiv:2611.32424](https://arxiv.org/abs/2611.32424) (preprint) — argues one
global subspace is insufficient and localises it.
**FoundAD** — Zhai, Zhou, Deng, Heckler, Navab & Busam,
[arXiv:2510.01934](https://arxiv.org/abs/2510.01934) (preprint) — "foundation
visual encoders are secretly few-shot anomaly detectors".

Together these mean the honest framing of our contribution cannot be "use
DINOv2 for few-shot AD". It has to be about *protocol, robustness, or
transfer* — which is what the gaps below are built around.

---

## 7. Few-shot protocols, side by side

So that we pick a comparable protocol rather than inventing one. Each row is
what the paper states about its own evaluation.

| Method | k values | Repeats | Which images form the support set | Notes |
|---|---|---|---|---|
| AnomalyDINO | 1, 2, 4, 8, 16 | 3 | **First k, second k, third k** train samples — deterministic, not random | Mean ± std over the 3 runs |
| PatchCore (as few-shot baseline) | 1, 2, 4 | 3 (as reproduced in AnomalyDINO Tab. 2) | Sampled from train/good | Introduced full-shot; used few-shot by later work |
| WinCLIP+ | 1, 2, 4, 8, 16 | 3 | Normal reference images | 8/16-shot figures in AnomalyDINO Tab. 2 come from a re-implementation |
| CAReg | few-shot | 10 separate experiments, distinct random support sets | Random | Explicitly targets support-set variance |
| VerdictAD | 1, 2, 4 | 3 random seeds | Randomly selected normal images from the official train split | Preprint |
| MuSc | — (zero-shot) | — | **None — uses the unlabelled test set** | Transductive; incompatible with our rule 2 |
| ObjectCore | 1, 2, 4 | not read | Few normal images, category-agnostic | WACV 2026 |
| ResAD | 2, 4 | 1 main + 2 extra groups (App. Tab. 8) | **Randomly selected and then fixed**; KMeans proposed in App. A.2 but not run | NeurIPS 2024 spotlight |
| SuperAD | 16 refs (fixed) | not reported | **Greedy coreset over DINOv2 CLS features** of all train images | Challenge report; no random-vs-coreset ablation |
| RareCLIP | — (online zero-shot) | not read | Random / K-means / greedy coreset / sequential coreset **compared** — but over accumulating *patch* features | ICCV 2025 |
| SubtleDC | low support sizes | 3 seeds | Drift-score selection of **how many** normals; ResNet-18 & EfficientNet-B0 | CVPRW 2026; reports lower variance than random |
| RadioCore | 1, 2, 4 | 3 runs | Random | CVPR 2026 **workshop** |
| VisionAD ("Search is All You Need") | 1, 2, 4 | not read | Random, then view-augmented | Argues k-shot should count samples, not images |

**Implication for our protocol.** To be comparable with the baseline we must
report k ∈ {1, 2, 4, 8, 16} on MVTec AD and VisA. To be *better* than the
baseline on honesty we should sample support sets **randomly from train/good
with recorded seeds and recorded file names** (already mandated by rule 2 of
CLAUDE.md) and report more than 3 draws. Where we compare against AnomalyDINO's
published figures we must note that theirs are first-k/second-k/third-k slices,
not random draws — otherwise the comparison is unfair in our favour.

Two further cautions from this table. First, **repeat counts across the field
are 1–3**, which is the premise of RQ1 rather than an incidental detail. Second,
**"k-shot" is not consistently defined**: VisionAD argues it should count
samples rather than images, so papers collecting multiple views per physical
sample are not strictly comparable with papers counting images. Any claim we
make about k must state which we mean.

---

## Reported results (from the papers, not ours)

**These are other people's numbers.** Reproduced here for orientation only. None
is a result of this project, and none may be copied into the README or report as
if it were. All values in %.

**Source: AnomalyDINO, [arXiv:2405.14529v3](https://arxiv.org/abs/2405.14529),
Table 2 — "Anomaly detection on MVTec-AD".** Mean ± std over 3 runs, where the
3 runs are the first/second/third k train samples. Classification columns are
image-level; segmentation columns are pixel-level.

| Shots | Method | Cls AUROC | Cls F1-max | Cls AP | Seg AUROC | Seg F1-max | Seg PRO |
|---|---|---|---|---|---|---|---|
| 1 | SPADE† | 81.0 ± 2.0 | 90.3 ± 0.8 | 90.6 ± 0.8 | 91.2 ± 0.4 | 42.4 ± 1.0 | 83.9 ± 0.7 |
| 1 | PatchCore† | 83.4 ± 3.0 | 90.5 ± 1.5 | 92.2 ± 1.5 | 92.0 ± 1.0 | 50.4 ± 2.1 | 79.7 ± 2.0 |
| 1 | WinCLIP+ | 93.1 ± 2.0 | 93.7 ± 1.1 | 96.5 ± 0.9 | 95.2 ± 0.5 | 55.9 ± 2.7 | 87.1 ± 1.2 |
| 1 | APRIL-GAN | 92.0 ± 0.3 | 92.4 ± 0.2 | 95.8 ± 0.2 | 95.1 ± 0.1 | 54.2 ± 0.0 | 90.6 ± 0.2 |
| 1 | AnomalyDINO-S (448) | 96.5 ± 0.4 | 96.0 ± 0.2 | 98.1 ± 0.3 | 96.3 ± 0.1 | 57.9 ± 0.8 | 91.7 ± 0.1 |
| 1 | AnomalyDINO-S (672) | **96.6 ± 0.4** | 95.8 ± 0.5 | 98.2 ± 0.2 | 96.8 ± 0.1 | 60.2 ± 1.1 | 92.7 ± 0.1 |
| 2 | WinCLIP+ | 94.4 ± 1.3 | 94.4 ± 0.8 | 97.0 ± 0.7 | 96.0 ± 0.3 | 58.4 ± 1.7 | 88.4 ± 0.9 |
| 2 | AnomalyDINO-S (672) | 96.9 ± 0.7 | 96.1 ± 0.3 | 98.2 ± 0.5 | 97.0 ± 0.2 | 61.0 ± 0.5 | 93.1 ± 0.2 |
| 4 | PatchCore† | 88.8 ± 2.6 | 92.6 ± 1.6 | 94.5 ± 1.5 | 94.3 ± 0.5 | 55.0 ± 1.9 | 84.3 ± 1.6 |
| 4 | WinCLIP+ | 95.2 ± 1.3 | 94.7 ± 0.8 | 97.3 ± 0.6 | 96.2 ± 0.3 | 59.5 ± 1.8 | 89.0 ± 0.8 |
| 4 | AnomalyDINO-S (672) | 97.7 ± 0.2 | 96.6 ± 0.0 | 98.7 ± 0.1 | 97.2 ± 0.1 | 61.8 ± 0.1 | 93.4 ± 0.1 |
| 8 | AnomalyDINO-S (672) | 98.2 ± 0.2 | 97.4 ± 0.2 | 99.1 ± 0.1 | 97.4 ± 0.1 | 62.3 ± 0.1 | 93.8 ± 0.1 |
| 16 | AnomalyDINO-S (672) | 98.4 ± 0.1 | 97.6 ± 0.1 | 99.3 ± 0.0 | 97.5 ± 0.0 | 62.7 ± 0.1 | 94.0 ± 0.1 |

† = introduced as a full-shot detector, used here as a few-shot one.

**Provenance caveat.** The non-AnomalyDINO rows above are *as compiled in
AnomalyDINO's Table 2*, not read from each original paper. Where a number is
load-bearing for our report we must re-read it from its own source. The paper
also notes its WinCLIP+ 8- and 16-shot figures come from a re-implementation
rather than the original authors.

**Source: AnomalyDINO, [arXiv:2405.14529v3](https://arxiv.org/abs/2405.14529),
Table 3 — "Anomaly detection on VisA".** Same protocol.

| Shots | Method | Cls AUROC | Cls F1-max | Cls AP | Seg AUROC | Seg F1-max | Seg PRO |
|---|---|---|---|---|---|---|---|
| 1 | WinCLIP+ | 83.8 ± 4.0 | 83.1 ± 1.7 | 85.1 ± 4.0 | 96.4 ± 0.4 | 41.3 ± 2.3 | 85.1 ± 2.1 |
| 1 | AnomalyDINO-S (448) | 85.6 ± 1.5 | 83.1 ± 1.1 | 86.6 ± 1.3 | 97.5 ± 0.1 | 41.9 ± 0.5 | 90.7 ± 0.5 |
| 1 | AnomalyDINO-S (672) | 87.4 ± 1.2 | 84.3 ± 0.5 | 89.0 ± 1.0 | 97.8 ± 0.1 | 45.1 ± 0.9 | 92.5 ± 0.5 |
| 2 | WinCLIP+ | 84.6 ± 2.4 | 83.0 ± 1.4 | 85.8 ± 2.7 | 96.8 ± 0.3 | 43.5 ± 3.3 | 86.2 ± 1.4 |
| 2 | AnomalyDINO-S (672) | 89.7 ± 1.3 | 86.3 ± 1.2 | 90.7 ± 0.8 | 98.0 ± 0.1 | 47.6 ± 0.5 | 93.4 ± 0.6 |

Note the much larger spread on VisA than MVTec-AD (±4.0 for WinCLIP+ at 1 shot)
and the gap between 448 and 672 — both relevant to gap A.

**Numbers deliberately not reproduced here.** Several papers above report
headline figures I could read only from search snippets or abstracts, not from a
named table in the paper. Those are omitted rather than quoted loosely. When a
specific comparison becomes load-bearing, fetch the paper and cite its table.

---

## Research gap

Four candidates. I am not choosing; §Recommendation says which I would take and
why. **These were subsequently decided by the project author** — see
[decisions.md](decisions.md) and [research_plan.md](research_plan.md).

A note on framing that applies to all four: after AnomalyDINO, SubspaceAD and
FoundAD, "frozen self-supervised features are strong few-shot anomaly detectors"
is established. A defensible B.Tech contribution is therefore more likely to be
about **how we measure, how robust it is, or whether it transfers** than about a
new scoring trick.

### Candidate A (re-scoped) — a controlled study of support-set sensitivity and selection

**Scope correction.** An earlier draft of this section proposed "discovering"
that support choice matters and that diversity-based selection might help. That
was wrong, and the prior work in [§2.1](#21-reference-set-selection--a-distinct-already-active-sub-thread)
is why. Stated explicitly before anything else:

#### What is NOT novel

| Claim | Already established by |
|---|---|
| Few-shot results depend strongly on which reference images are chosen | **AnomalyDINO itself** — App. A p. 12 (names *Capsule*, *Cashew*, *PCB4* as high-variance) and **App. B.2 "The importance of informative reference samples"** p. 14 |
| Variance is worst at 1–2 shots and falls as references are added | AnomalyDINO App. A p. 12 and App. B.2 p. 14 |
| Random selection is questionable; cluster-based (KMeans) selection is a sensible alternative | **ResAD** App. A.2, pp. 14–15 (NeurIPS 2024 spotlight) — proposed, not evaluated |
| Greedy coreset selection over **DINOv2 CLS features** of training images, instead of random sampling, as a reference-selection method | **SuperAD** pp. 3, 5 — implemented |
| Random vs K-means vs greedy coreset vs sequential coreset compared head-to-head | **RareCLIP** (ICCV 2025) — in an online zero-shot patch-bank setting |
| Diversity-aware selection lowers variance versus random selection | **SubtleDC** (CVPRW 2026) — CNN backbones, quantization setting |
| Diversity/coreset selection yields only small average gains | **Geometry over Density** — ≈ +1.0 AUROC over random, in few-shot cross-domain OOD |

A project cannot claim the observation, the idea, or the mechanism. What is left
is narrower: **nobody has run these strategies against each other under one
identical DINOv2 patch-kNN pipeline, at matched small k, over enough draws to
describe a distribution rather than a mean, and asked whether the resulting
spread invalidates published rankings.** Every study above reports 1–3 repeats;
SuperAD fixes 16 references and runs no ablation; RareCLIP's setting is
zero-shot and operates on patch features; SubtleDC uses CNNs and targets support
*size* under quantization.

#### What would be novel, stated conservatively

Not a method. A **measurement**: a like-for-like quantification of how much
support-set choice moves few-shot AD, whether any label-free selection rule
beats random once the full distribution is visible, and whether such a rule
survives transfer to a dataset it was not chosen on. The honest headline is
"how much does this actually matter, and does the field's 3-run protocol support
its own conclusions", not "we propose diversity selection".

#### Research questions

**RQ1 — Sensitivity.** Over many random support draws (target N ≈ 30 per
category per k) at k ∈ {1, 2, 4, 8}, what is the **distribution** — not just
mean ± std — of image- and pixel-level performance? How does it compare for
**DINOv2 (ViT-S/14)** versus a **CNN backbone (WideResNet-50, the PatchCore
default)**? And critically: **is the interquartile range, or the best-minus-worst
gap, larger than the margins separating published methods** in the
[reported-results table](#reported-results-from-the-papers-not-ours)? From
AnomalyDINO's Table 2, WinCLIP+ → AnomalyDINO-S at 1-shot is a 3.5-point AUROC
gap, and the 4-shot gap between AnomalyDINO-S (448) and (672) is 0.1 — if
support spread exceeds the latter, resolution comparisons at that granularity
are not supported by 3 runs.

**RQ2 — Selection.** Under one identical patch-kNN pipeline, with only the
selection rule varying: **random**, **K-means medoids** (the ResAD proposal,
actually implemented), **greedy coreset over DINOv2 CLS features** (the SuperAD
rule, reproduced at matched small k), and at least one further label-free rule
from the literature — candidates being **sequential coreset** (RareCLIP) and
**facility-location** (Geometry over Density). Report the full distribution for
each, and the gain *relative to the sensitivity measured in RQ1*. A selection
rule that improves the mean by less than the spread it is competing against has
not earned a recommendation.

**RQ3 — Cross-domain.** Choose the selection strategy **and** the pipeline
hyperparameters (resolution, layer, aggregation) on **MVTec AD only, using
train/good splits only**, then evaluate **frozen** on **VisA**. Does the winning
strategy stay the winner? This is the question none of the prior work asks —
SuperAD, RareCLIP and SubtleDC each fix a strategy and report on the datasets
they tuned on.

**RQ4 (optional) — Contaminated support sets.** How fast does performance
degrade when one of k support images is not actually normal?

*How to do RQ4 without test-set leakage.* The obvious approach — draw
contaminants from the test split's anomalous images — touches test data and is
**not permitted** by rule 2 of [CLAUDE.md](../CLAUDE.md). Three admissible
options, in order of preference:

1. **Synthetic corruption of train/good images only.** Apply defect-like
   corruptions (cut-paste from other *train/good* images, local blur, scratch
   synthesis) to a train/good image and insert it as a contaminant. Nothing from
   test is read. The limitation — synthetic defects are not real defects — must
   be stated, not hidden.
2. **Cross-category contamination.** Insert a train/good image from a
   *different* category as the contaminant. Fully leakage-free, and it measures
   robustness to a gross support error rather than a subtle defect.
3. **A held-out anomalous split carved from train**, where the dataset provides
   anomalous training images at all. MVTec AD's train split is normal-only, so
   this is unavailable there; it must not be faked by borrowing from test.

Whichever is used, the contaminant source is recorded in the results file, and
the report states that the test split was read exactly once, for scoring.

#### Experiment design

Fix one faithful DINOv2 patch-kNN pipeline. **Cache features once per (image,
backbone, resolution)**; every (k, strategy, draw) then reuses them, so cost is
dominated by one extraction pass rather than by N. Sample support sets **only
from train/good**, recording seed and chosen file names to disk per rule 2.
Report distributions (min, Q1, median, Q3, max) alongside mean ± std, and always
report the sensitivity baseline next to any selection gain.

#### Compute on one T4, ~30 GPU-h/week

Feature extraction dominates: MVTec AD (15 categories) + VisA (12) × 2 backbones
× the resolutions needed for RQ3, a few GPU-hours per (backbone, resolution)
pass. Scoring at k ≤ 8 is cheap and CPU-feasible. **Estimate: 2–3 weeks**,
up from the 1–2 weeks claimed before re-scoping, because RQ1 now needs a second
backbone and RQ3 needs a second dataset evaluated frozen. Still comfortably
inside budget, and it degrades gracefully: RQ1 alone is a complete result if
time runs short.

#### Risk of a negative result

**Higher than I previously stated, and now partly known in advance.** Geometry
over Density reports ≈ +1.0 AUROC for diversity selection over random in a
related task, and SubtleDC's gain is mainly in *variance* rather than mean. So
the most likely outcome for RQ2 is **"selection barely beats random on the mean,
and mainly tightens the spread"** — which is close to what SubtleDC already
reports for CNNs. Treat a large RQ2 gain as the surprising outcome, not the
expected one.

#### What we learn even if negative

RQ1 is the load-bearing question and it **cannot return nothing**: it yields a
number for how much support choice moves performance on DINOv2 versus a CNN. If
that spread exceeds the margins separating published methods, the finding is
that **three-run reporting cannot support the rankings built on it** — a protocol
result, citable, and directly supporting the stricter protocol this project
already follows. If the spread is small, that is also worth stating: it would
mean DINOv2 features make few-shot AD robust to support choice, which
strengthens the case for vision-only pipelines and partially reframes
AnomalyDINO's own Appendix B.2 caveat as category-specific rather than general.
RQ3 is informative either way for the same reason.

### Candidate B — Does the non-learned configuration transfer across datasets?

**Research question.** Patch-NN AD has many non-learned choices — resolution,
which backbone layer, masking, score aggregation, normalisation. Are published
settings dataset-specific, and how much performance is lost when a configuration
chosen on one dataset is applied frozen to another?

**Why it is not already answered.** AnomalyDINO reports two resolutions (448,
672) with different trade-offs and uses PCA-based masking with a documented
failure mode, i.e. configuration is visibly tuned. InCTRL
([arXiv:2403.06495](https://arxiv.org/abs/2403.06495)) pursues a generalist
detector but changes the method rather than auditing configuration transfer. A
recent critical review of data-usage protocols
([arXiv:2612.03819](https://arxiv.org/abs/2612.03819), preprint) argues
comparison boundaries in this field are poorly drawn, which supports the premise
without answering it.

**Experiment.** Leave-one-dataset-out. Select configuration on dataset A using
**train splits only**, then evaluate frozen on B and C. Datasets: MVTec AD, VisA,
MPDD, BTAD. Report the loss from transferring versus tuning in-domain.

**Compute.** Heavier: a configuration grid × categories × datasets. Caching
features per (dataset, resolution, layer) keeps it feasible, but each new
resolution is a fresh extraction pass. Estimate **three to four weeks**, and it
needs ≥4 datasets downloaded and organised.

**Risk of a negative result.** Moderate — configurations may transfer fine.

**What we learn even if negative.** "The recipe is robust across datasets" is a
genuinely useful claim, and it is what a practitioner wants to know. Either
direction is reportable.

### Candidate C — What happens when the few normal images aren't actually normal?

**Research question.** Every memory-bank method assumes the support set is
clean. At k ≤ 8, one contaminated image is 12–100% of the bank. How fast does
performance degrade, and does a cheap trusted-seed filter recover it?

**Overlap note.** This is now **RQ4 of candidate A**, not an independent gap. If
A is taken, C comes with it as an optional fourth question; it is retained here
as a standalone only in case A is rejected.

**Why it is not already answered.** Kalantary & Khoramdel
([arXiv:2608.22082](https://arxiv.org/abs/2608.22082), preprint) study exactly
this for DINOv2 memory banks and report that a small controlled contamination
rate sharply degrades AUPRC — but on Severstal steel data with large reference
banks, which is a different regime from k ≤ 8 on MVTec/VisA. The extreme
few-shot case, where a single bad image dominates, is not covered.

**Experiment.** Inject contaminants into the support set at rate 1/k and measure
the degradation curve against clean support, then test a trusted-seed filter
(keep one verified-normal image, reject candidate support patches far from it).
**Contaminants must come from the leakage-free sources listed under RQ4 of
candidate A** — synthetic corruption of train/good, or cross-category train/good
images — not from the test split. An earlier draft of this section proposed
drawing them from the test anomalous set "used only as contamination"; that
would still read test data to build the model and is forbidden by rule 2 of
CLAUDE.md. Corrected here.

**Compute.** Low to moderate — reuses the cached-feature pipeline from A.
Estimate **one to two weeks**.

**Risk of a negative result.** Low risk of *no* result (it will degrade), high
risk of an *uninteresting* one ("contamination is bad").

**What we learn even if negative.** A sensitivity curve is directly practical for
deployment, where "a few known-good images" is exactly the assumption that fails
on a factory floor. Pairs naturally with A.

### Candidate D — Where exactly does patch-NN fail on logical anomalies?

**Research question.** Diagnose, at k ≤ 8, which MVTec LOCO logical anomaly types
DINOv2 patch-NN misses, and whether a cheap set-level statistic added on top
recovers part of the gap without training a detector.

**Why it is largely answered already.** This was the most attractive gap until
**ObjectCore (WACV 2026)**, which addresses few-shot logical AD directly with
object representations and bipartite matching and reports 1/2/4-shot LOCO
results. SINBAD already makes the set-features argument, and PSAD the
part-composition one. A failure-mode *diagnosis* is still arguably open, but the
headroom for a new method is small.

**Compute.** Moderate — LOCO is 5 categories. Two to three weeks.

**Risk of a negative result.** **High**, and worse, high risk of being
*pre-empted*. Also note the metric trap: LOCO's native metric is sPRO and recent
papers substitute AUPRO or AUROC, so comparisons need care.

**What we learn even if negative.** A clear characterisation of the failure modes,
useful as a report chapter, but weak as a headline contribution.

### Recommendation

**Still A, but as a measurement study and with reduced expectations** — and the
re-scoping genuinely weakened it, so this is a narrower recommendation than the
one in the previous draft.

1. **RQ1 is the part that holds up.** Nobody has characterised the distribution
   of few-shot performance over many draws, compared DINOv2 against a CNN on
   that axis, or asked whether the spread exceeds the margins the field's
   rankings rest on. SubtleDC comes closest and uses CNNs under quantization
   with 3 seeds. RQ1 cannot return nothing.
2. **RQ2 is now a reproduction-and-comparison, not a proposal.** SuperAD already
   implements DINOv2-CLS greedy coreset; ResAD already proposes KMeans; RareCLIP
   already compares the four strategies in a different setting. Our contribution
   is putting them under one pipeline at matched small k with distributions
   reported — real, but modest. Expect a small effect (≈1 AUROC, per Geometry
   over Density).
3. **RQ3 is the most under-served question** and the one I would protect if time
   runs short after RQ1. No prior work tests whether a selection strategy chosen
   on one dataset stays best on another.
4. **It still fits the compute budget** (2–3 weeks) and still reinforces the
   project's own protocol discipline.

**Against A, more forcefully than before.** It is a measurement contribution in a
sub-area that now has at least six papers touching it, and the headline result
may be "support choice matters about as much as everyone already said, and
selection helps a little". That is honest and publishable as a workshop-level
protocol study, but it is not a strong method claim. If a method were required,
**B** (configuration-transfer audit) would be the better fit, and it has not been
pre-empted in the way A has. **D** is best avoided, given ObjectCore and now also
PyramidCore from the same group.

**A genuine alternative — and the one that was adopted:** fold RQ1 and RQ3
into candidate B. "Which support images, which resolution, which layer — chosen
on MVTec, evaluated frozen on VisA" is one coherent study of *how much of
published few-shot performance is selection and configuration rather than
method*. That framing is larger than A, not yet taken, and still one pipeline.

**Outcome.** The author adopted the merged RQ1 + RQ3 framing. The resulting plan
is [research_plan.md](research_plan.md); the decisions and their reasoning are in
[decisions.md](decisions.md). Nothing here has been written into the project
configs — `configs/` still holds only its README.

---

## Unverified

Encountered in searches but **not** verified against arXiv, a venue page, or an
official repository. **Not cited above, and not to be cited until verified.**

- A survey preprint on preprints.org reporting a "cross-domain transfer wall"
  with a large in-domain versus cross-domain gap. Hosted on a non-peer-reviewed
  preprint server; identifier and claims unverified.
- **UniAd** (unified adversarial alignment for cross-domain industrial AD),
  attributed to an ACM venue. Not verified. Note the name collides confusingly
  with the verified **UniAD** (NeurIPS 2022) above — do not conflate them.
- **GPGA** (mixture-of-Gaussian prompt geometric adjustment, zero-shot), Springer.
  Not verified.
- **PFAD** (parameter-efficient cross-domain AD), MDPI. Not verified.
- **THFR** (template-guided hierarchical feature restoration), commonly cited as
  ICCV 2023. No arXiv record found by title search; not verified.
- **ComAD** (component-aware AD). Not verified.
- **CAD-SD** dataset, referenced by ObjectCore. Not independently verified.
- Specific performance figures quoted in search summaries for ObjectCore,
  VerdictAD, LogSAD, SubspaceAD and the budgeted-memory preprint. The *papers*
  are verified; those particular numbers were not read from a named table and so
  are excluded from the results tables above.

Partially verified, listed for completeness: **PALADIN** (Basaran, CVPR 2026 VAND
workshop) — title and venue confirmed from
[CVF Open Access](https://openaccess.thecvf.com/content/CVPR2026W/VAND/papers/Basaran_PALADIN_Prompt-Aligned_Localization_and_Anomaly_Detection_with_DINOv3_CVPRW_2026_paper.pdf),
but only a single author name was recoverable from the page, so the author list
may be incomplete.

---

## References

Verified entries. Ordered by section. Author lists are abbreviated with "et al."
beyond six names; full lists are in the linked records.

**Full-shot**

1. Cohen, N. & Hoshen, Y. *Sub-Image Anomaly Detection with Deep Pyramid Correspondences*. arXiv:2005.02357, 2020. https://arxiv.org/abs/2005.02357
2. Defard, T., Setkov, A., Loesch, A. & Audigier, R. *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization*. ICPR 2020 Workshop on Industrial Machine Learning. arXiv:2011.08785. https://arxiv.org/abs/2011.08785
3. Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T. & Gehler, P. *Towards Total Recall in Industrial Anomaly Detection*. CVPR 2022. arXiv:2106.08265. https://arxiv.org/abs/2106.08265
4. Liu, Z., Zhou, Y., Xu, Y. & Wang, Z. *SimpleNet: A Simple Network for Image Anomaly Detection and Localization*. CVPR 2023. arXiv:2303.15140. https://arxiv.org/abs/2303.15140
5. Batzner, K., Heckler, L. & König, R. *EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies*. WACV 2024 (Oral), pp. 128–138. arXiv:2303.14535. https://arxiv.org/abs/2303.14535
6. You, Z., Cui, L., Shen, Y., Yang, K., Lu, X., Zheng, Y. et al. *A Unified Model for Multi-class Anomaly Detection*. NeurIPS 2022. arXiv:2206.03687. https://arxiv.org/abs/2206.03687

**Few-shot**

7. Huang, C., Guan, H., Jiang, A., Zhang, Y., Spratling, M. & Wang, Y.-F. *Registration based Few-Shot Anomaly Detection*. ECCV 2022 (Oral). arXiv:2207.07361. https://arxiv.org/abs/2207.07361
8. Xie, G., Wang, J., Liu, J., Zheng, F. & Jin, Y. *Pushing the Limits of Fewshot Anomaly Detection in Industry Vision: Graphcore*. arXiv:2301.12082, 2023. https://arxiv.org/abs/2301.12082
9. Jeong, J., Zou, Y., Kim, T., Zhang, D., Ravichandran, A. & Dabeer, O. *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*. CVPR 2023. arXiv:2303.14814. https://arxiv.org/abs/2303.14814
10. Li, X., Zhang, Z., Tan, X., Chen, C., Qu, Y., Xie, Y. et al. *PromptAD: Learning Prompts with only Normal Samples for Few-Shot Anomaly Detection*. CVPR 2024. arXiv:2404.05231. https://arxiv.org/abs/2404.05231
11. Zhu, J. & Pang, G. *Toward Generalist Anomaly Detection via In-context Residual Learning with Few-shot Sample Prompts*. CVPR 2024. arXiv:2403.06495. https://arxiv.org/abs/2403.06495
12. Huang, C., Guan, H., Jiang, A., Zhang, Y., Spratling, M., Wang, X. et al. *Few-Shot Anomaly Detection via Category-Agnostic Registration Learning*. TNNLS 2024. arXiv:2406.08810. https://arxiv.org/abs/2406.08810
13. Damm, S., Laszkiewicz, M., Lederer, J. & Fischer, A. *AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2*. WACV 2025 (Oral). arXiv:2405.14529. https://arxiv.org/abs/2405.14529

**Reference / support selection**

13b. Yao, X., Chen, Z., Gao, C., Zhai, G. & Zhang, C. *ResAD: A Simple Framework for Class Generalizable Anomaly Detection*. NeurIPS 2024 (Spotlight). arXiv:2410.20047. https://arxiv.org/abs/2410.20047 — reference-selection discussion in Appendix A.2, pp. 14-15.
13c. Zhang, H., Chen, H., Cheng, Y., Wu, S., Sun, L., Han, L. et al. *SuperAD: A Training-free Anomaly Classification and Segmentation Method for CVPR 2025 VAND 3.0 Workshop Challenge Track 1: Adapt & Detect*. arXiv:2505.19750. https://arxiv.org/abs/2505.19750 — DINOv2-CLS greedy coreset reference selection, pp. 3, 5.
13d. He, J., Cao, M., Peng, S. & Xie, Q. *RareCLIP: Rarity-aware Online Zero-shot Industrial Anomaly Detection*. ICCV 2025, pp. 24478-24487. https://openaccess.thecvf.com/content/ICCV2025/html/He_RareCLIP_Rarity-aware_Online_Zero-shot_Industrial_Anomaly_Detection_ICCV_2025_paper.html — code: https://github.com/hjf02/RareCLIP
13e. Shinde, T. *SubtleDC: Drift-Guided Coreset Selection for Robust Few-Shot Industrial Anomaly Detection under Fixed Post-Training Quantization*. CVPR 2026 Workshop (SVC). https://openaccess.thecvf.com/content/CVPR2026W/SVC/html/Shinde_SubtleDC_Drift-Guided_Coreset_Selection_for_Robust_Few-Shot_Industrial_Anomaly_Detection_CVPRW_2026_paper.html
13f. Wang, Q., Guo, J., Gao, S., Wang, H., Xiong, L., Hu, J. et al. *Search is All You Need for Few-shot Anomaly Detection*. arXiv:2504.11895. https://arxiv.org/abs/2504.11895
13g. Ali, M. A. M. E. M., Iqbal, E., Khan, S. U. & Abdulrahman, Y. *RadioCore: Few-Shot Industrial Anomaly Segmentation with Multi-Scale Radio ViT Features*. CVPR 2026 Workshop (4th Workshop on Vision Based Industrial Inspection). https://openaccess.thecvf.com/content/CVPR2026W/VISION26/papers/Ali_RadioCore_Few-Shot_Industrial_Anomaly_Segmentation_with_Multi-Scale_Radio_ViT_Features_CVPRW_2026_paper.pdf
13h. Wang, R., Qian, Y., Yu, F., Lu, Y., Wang, D., Zhang, H. et al. *PADFormer: Pose-agnostic Anomaly Detection from Sparse View Images*. ECCV 2026 (Oral). arXiv:2608.04210. https://arxiv.org/abs/2608.04210
13i. Li, S., Qin, Y., Li, J., Peris, C., Bauer, L., Zimmermann, R. et al. *Geometry over Density: Few-Shot Cross-Domain OOD Detection*. arXiv:2605.03410. https://arxiv.org/abs/2605.03410
13j. Mao, R., Fulir, J., Garth, C. & Gospodnetic, P. *Sequential PatchCore: Anomaly Detection for Surface Inspection using Synthetic Impurities*. arXiv:2501.09579. https://arxiv.org/abs/2501.09579
13k. Fucka, M., Zavrtanik, V. & Skocaj, D. *PyramidCore - Feature Pyramids for Few-Shot Logical Anomaly Detection*. 2026 IEEE 23rd Mediterranean Electrotechnical Conference (MELECON), 2026. Listed on the authors' lab page: https://vicos.si/publications/

**Zero-shot / training-free**

14. Chen, X., Han, Y. & Zhang, J. *APRIL-GAN: A Zero-/Few-Shot Anomaly Classification and Segmentation Method for CVPR 2023 VAND Workshop Challenge Tracks 1&2*. arXiv:2305.17382. https://arxiv.org/abs/2305.17382
15. Zhou, Q., Pang, G., Tian, Y., He, S. & Chen, J. *AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection*. ICLR 2024. arXiv:2310.18961. https://arxiv.org/abs/2310.18961
16. Li, X., Huang, Z., Xue, F. & Zhou, Y. *MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images*. ICLR 2024. arXiv:2401.16753. https://arxiv.org/abs/2401.16753
17. Cao, Y., Zhang, J., Frittoli, L., Cheng, Y., Shen, W. & Boracchi, G. *AdaCLIP: Adapting CLIP with Hybrid Learnable Prompts for Zero-Shot Anomaly Detection*. ECCV 2024. doi:10.1007/978-3-031-72761-0_4. arXiv:2407.15795. https://arxiv.org/abs/2407.15795
18. Salehi, A., Salehi, M., Hosseini, R., Snoek, C. G. M., Yamada, M. & Sabokrou, M. *Crane: Context-Guided Prompt Learning and Attention Refinement for Zero-Shot Anomaly Detection*. BMVC 2026. arXiv:2504.11055. https://arxiv.org/abs/2504.11055

**Backbones**

19. Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V. et al. *DINOv2: Learning Robust Visual Features without Supervision*. arXiv:2304.07193. https://arxiv.org/abs/2304.07193 — Apache 2.0.
20. Darcet, T., Oquab, M., Mairal, J. & Bojanowski, P. *Vision Transformers Need Registers*. arXiv:2309.16588. https://arxiv.org/abs/2309.16588
21. Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C. et al. *DINOv3*. arXiv:2508.10104, 2025. https://arxiv.org/abs/2508.10104 — custom DINOv3 License, https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md

**Logical anomalies**

22. Bergmann, P., Batzner, K., Fauser, M., Sattlegger, D. & Steger, C. *Beyond Dents and Scratches: Logical Constraints in Unsupervised Anomaly Detection and Localization*. IJCV 130, 947–969, 2022. doi:10.1007/s11263-022-01578-9. https://doi.org/10.1007/s11263-022-01578-9
23. Kim, S., An, S., Chikontwe, P., Kang, M. et al. *Few Shot Part Segmentation Reveals Compositional Logic for Industrial Anomaly Detection*. AAAI 2024. arXiv:2312.13783. https://arxiv.org/abs/2312.13783
24. Cohen, N., Tzachor, I. & Hoshen, Y. *Set Features for Anomaly Detection*. arXiv:2311.14773. https://arxiv.org/abs/2311.14773
25. Jin, E., Feng, Q., Mou, Y., Decker, S., Lakemeyer, G., Simons, O. et al. *LogicAD: Explainable Anomaly Detection via VLM-based Text Feature Extraction*. AAAI 2025. arXiv:2501.01767. https://arxiv.org/abs/2501.01767
26. Zhang, J., Wang, G., Jin, Y. & Huang, D. *Towards Training-free Anomaly Detection with Vision and Language Foundation Models*. CVPR 2025. arXiv:2503.18325. https://arxiv.org/abs/2503.18325
27. Kwon, Y., Moon, D., Oh, Y. & Yoon, H. *LogicQA: Logical Anomaly Detection with Vision Language Model Generated Questions*. ACL 2025 (Industry Track). arXiv:2503.20252. https://arxiv.org/abs/2503.20252
28. Fučka, M., Zavrtanik, V. & Skočaj, D. *ObjectCore — Efficient Few-shot Logical Anomaly Detection using Object Representations*. WACV 2026. https://openaccess.thecvf.com/content/WACV2026/papers/Fucka_ObjectCore_-_Efficient_Few-shot_Logical_Anomaly_Detection_using_Object_Representations_WACV_2026_paper.pdf
29. Ji, C., Lu, J., Luo, Z., Wan, F., Chen, Q. & Zhong, W. *SGDB: Semantic-Geometric Decoupling and Evidence Binding for Logical Anomaly Detection*. arXiv:2610.34897, 2026 (preprint). https://arxiv.org/abs/2610.34897
30. Efe, U. & Temizel, A. *Robust Logical Anomaly Detection under Capture Shifts via Synthetic Anomalies*. arXiv:2610.18295, 2026 (preprint). https://arxiv.org/abs/2610.18295

**Recent (2025–2026)**

31. Zhai, G., Zhou, Y., Deng, X., Heckler, L., Navab, N. & Busam, B. *Foundation Visual Encoders Are Secretly Few-Shot Anomaly Detectors*. arXiv:2510.01934, 2025 (preprint). https://arxiv.org/abs/2510.01934
32. Guo, J., Lu, S., Fan, L., Li, Z., Di, D., Song, Y. et al. *Dinomaly2: A Unified Framework for Unsupervised Image Anomaly Detection*. arXiv:2510.17611 (extended version of CVPR 2025). https://arxiv.org/abs/2510.17611
33. Lendering, C., Akdag, E. & Bondarev, E. *SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling*. CVPR 2026. arXiv:2602.23013. https://arxiv.org/abs/2602.23013
34. Pröll, D. & Hegenbart, S. *One Subspace Is Not Enough: LocalSubspaceAD for Training-Free Few-Shot Anomaly Detection*. arXiv:2611.32424, 2026 (preprint). https://arxiv.org/abs/2611.32424
35. Psiris, A., Panagakis, Y., Vakalopoulou, M. & Papadopoulos, G. Th. *GATE-AD: Graph Attention Network Encoding For Few-Shot Industrial Visual Anomaly Detection*. NeurIPS 2026 (Main Track). arXiv:2603.15300. https://arxiv.org/abs/2603.15300
36. Kalantary, H. & Khoramdel, J. *When More References Hurt: Contamination-Aware DINOv2 Memory Banks for Few-Shot Steel Defect Detection*. arXiv:2608.22082, 2026 (preprint). https://arxiv.org/abs/2608.22082
37. Chen, Z. & Yu, S. *Budgeted Memory Updates and Selective High-Resolution Refinement for Few-Shot Industrial Anomaly Detection*. arXiv:2612.16943, 2026 (preprint). https://arxiv.org/abs/2612.16943
38. Lai, T. & Armanfard, N. *CompActAD: Composition-Activated Nearest-Neighbor Matching for Language-Free Few-Shot Visual Anomaly Detection*. arXiv:2612.14091, 2026 (preprint). https://arxiv.org/abs/2612.14091
39. Sun, S., Luo, W., Wang, Y., Li, R., Chen, R., Liu, J. et al. *VerdictAD: Few-Shot Anomaly Detection via Decision-Guided Refinement*. arXiv:2611.02654, 2026 (preprint). https://arxiv.org/abs/2611.02654
40. Zhang, J., Zhang, W., Low, F. W., Mun, H. K., Tan, P. & Hum, Y. C. *Data-Usage Protocols in Industrial Anomaly Detection: A Critical Review of Comparison Boundaries and Deployment Requirements*. arXiv:2612.03819, 2026 (preprint). https://arxiv.org/abs/2612.03819
41. Roming, L., Lehnerer, F., Funk, J. V., Michel, A., Maier, G., Längle, T. et al. *SuperADD: Training-free Class-agnostic Anomaly Segmentation — CVPR 2026 VAND 4.0 Workshop Challenge Industrial Track*. arXiv:2605.14808. https://arxiv.org/abs/2605.14808
42. Liao, J., Su, Y., Tu, R.-C., Jin, Z., Sun, W., Li, Y. et al. *AD-FM: Multimodal LLMs for Anomaly Detection via Multi-Stage Reasoning and Fine-Grained Reward Optimization*. arXiv:2508.04175. https://arxiv.org/abs/2508.04175
43. Tan, R., Lin, F., Luo, J., Qiu, M., Cui, K., Wang, M. et al. *IndusAgent: Agentic Reinforcement Learning for Cross-Category Industrial Anomaly Detection*. arXiv:2605.20682, 2026 (preprint). https://arxiv.org/abs/2605.20682
44. Aberle, M., Landgraf, S. & Ulrich, M. *Revisiting Few-Shot Multimodal Anomaly Detection without Heuristic Pre- and Post-Processing*. arXiv:2612.02050, 2026 (preprint). https://arxiv.org/abs/2612.02050
45. Wu, X., Gao, R., Lin, Y., Hong, Y., Li, C., Li, W. et al. *ADClaw: A Programmable Visual Agent for Industrial Anomaly Detection and Understanding*. arXiv:2611.34591, 2026 (preprint). https://arxiv.org/abs/2611.34591
46. Deng, J. *Distribution-free false-alarm calibration and chance-corrected spatial evaluation for industrial anomaly detection*. arXiv:2608.15090, 2026 (preprint). https://arxiv.org/abs/2608.15090
