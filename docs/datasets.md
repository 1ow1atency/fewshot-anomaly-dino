# Datasets

Survey of the datasets this project uses, verified against official sources.
Written 2026-12-22. **No dataset has been downloaded**; every figure here comes
from an official page, an official paper, official evaluation code, or an
official download server's HTTP headers.

Leakage and protocol rules are **not** repeated here — they live in
[research_plan.md](research_plan.md) (§2 protocol, §2.3 the pre-registered
category split, §3 metrics). This file records only what the datasets *are*:
names, counts, structure, licences, and how to obtain them. Where a dataset
detail constrains the protocol, it is cross-referenced rather than restated.

## Provenance of every number below

| Marker | Meaning |
|---|---|
| **[page]** | Stated on the official dataset page |
| **[paper]** | From the official paper, with table/page cited |
| **[code]** | Read from the dataset's own official evaluation/utility code |
| **[header]** | Measured from the official download server's HTTP response headers |
| **[csv]** | Computed from the dataset's own official split files |
| **TBD** | Not verified from an official source; must not be quoted as fact |

Two sources I could **not** read, so nothing is attributed to them: the MVTec AD
IJCV 2021 paper and the MVTec LOCO IJCV 2022 paper, both of which redirect to a
Springer login. The MVTec AD numbers below therefore come from the **CVPR 2019**
paper, whose PDF MVTec hosts itself.

---

## 1. MVTec AD — primary development dataset

- **Official page:** https://www.mvtec.com/company/research/datasets/mvtec-ad
- **Paper (CVPR 2019), PDF hosted by MVTec:**
  https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/05_research_teaching/datasets/mvtec_ad.pdf
  — Bergmann, Fauser, Sattlegger, Steger, *MVTec AD – A Comprehensive
  Real-World Dataset for Unsupervised Anomaly Detection*.
- **Extended journal version:** IJCV 2021, doi
  [10.1007/s11263-020-01400-4](https://doi.org/10.1007/s11263-020-01400-4)
  (login-gated; not read).
- **Official evaluation code:**
  https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_ad_evaluation.tar.xz

### 1.1 Scale

**5,354 images** in 15 categories — 5 textures and 10 objects **[paper, Tab. 1]**.
The official page says only "over 5000 high-resolution images ... fifteen
different object and texture categories" **[page]**; the exact total is the
paper's. Table 1's columns sum to 3,629 + 467 + 1,258 = 5,354, which I verified
arithmetically.

Images were captured with a 2048 × 2048 industrial RGB sensor and two bilateral
telecentric lenses, then cropped, so **all resolutions fall between 700 × 700
and 1024 × 1024** **[paper, §4, p. 5]**.

> **Three categories are single-channel.** *grid*, *screw* and *zipper* "are made
> available solely as single-channel images" **[paper, §4, p. 5]**. DINOv2 and
> WideResNet-50 both expect 3-channel input, so these must be channel-triplicated
> at load time. The pre-registered split puts *screw* in DEV and *grid* and
> *zipper* in HELD-OUT, so **both halves exercise this path** — see §1.5.

### 1.2 Per-category counts — Table 1 of the CVPR 2019 paper

Reproduced exactly as printed **[paper, Tab. 1, p. 4]**. "Image side length" is
the paper's own column name; images are square at that size.

| Category | Dir name | # Train | # Test (good) | # Test (defective) | # Defect groups | # Defect regions | Side length |
|---|---|---:|---:|---:|---:|---:|---:|
| **Textures** |
| Carpet | `carpet` | 280 | 28 | 89 | 5 | 97 | 1024 |
| Grid | `grid` | 264 | 21 | 57 | 5 | 170 | 1024 |
| Leather | `leather` | 245 | 32 | 92 | 5 | 99 | 1024 |
| Tile | `tile` | 230 | 33 | 84 | 5 | 86 | 840 |
| Wood | `wood` | 247 | 19 | 60 | 5 | 168 | 1024 |
| **Objects** |
| Bottle | `bottle` | 209 | 20 | 63 | 3 | 68 | 900 |
| Cable | `cable` | 224 | 58 | 92 | 8 | 151 | 1024 |
| Capsule | `capsule` | 219 | 23 | 109 | 5 | 114 | 1000 |
| Hazelnut | `hazelnut` | 391 | 40 | 70 | 4 | 136 | 1024 |
| Metal Nut | `metal_nut` | 220 | 22 | 93 | 4 | 132 | 700 |
| Pill | `pill` | 267 | 26 | 141 | 7 | 245 | 800 |
| Screw | `screw` | 320 | 41 | 119 | 5 | 135 | 1024 |
| Toothbrush | `toothbrush` | 60 | 12 | 30 | 1 | 66 | 1024 |
| Transistor | `transistor` | 213 | 60 | 40 | 4 | 44 | 1024 |
| Zipper | `zipper` | 240 | 32 | 119 | 7 | 177 | 1024 |
| **Total** | | **3629** | **467** | **1258** | **73** | **1888** | — |

Notes that matter for us:

- **`toothbrush` has only 60 training images** — the smallest pool any support
  draw is sampled from, and the only category with a single defect group. It is
  in HELD-OUT.
- **Defect-group counts vary 1–8**, so per-category pixel metrics are not
  comparably conditioned; this is why §3 of the plan reports per category.
- The train split is **defect-free only** **[page]**, which is what makes
  `train/good` the legitimate source of support images (plan §2.1).

### 1.3 Exact directory names

Taken from MVTec's own evaluation code, `generic_util.py`, which asserts against
this list **[code]**:

```python
OBJECT_NAMES = ['bottle', 'cable', 'capsule', 'carpet', 'grid',
                'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
                'tile', 'toothbrush', 'transistor', 'wood', 'zipper']
```

All lowercase; **`metal_nut` carries an underscore**; there is no `metal nut`,
`metalnut` or `MetalNut`. These are the strings our configs must use.

### 1.4 Folder structure and annotation format

```
<DATA_ROOT>/mvtec_anomaly_detection/
└── <category>/
    ├── train/
    │   └── good/                 000.png, 001.png, ...
    ├── test/
    │   ├── good/                 000.png, ...
    │   └── <defect_type>/        000.png, ...        e.g. broken_large, contamination
    └── ground_truth/
        └── <defect_type>/        000_mask.png, ...
```

- `test/` and `ground_truth/` are **verified [code]**: the official
  `evaluate_experiment.py` builds `path.join(dataset_base_dir, object_name,
  'test')` and `path.join(..., 'ground_truth')`, iterates the subdirectories of
  `test/`, treats the subdirectory literally named `good` as the anomaly-free
  one, and for every other subdirectory expects a mask at
  `<gt_base_dir>/<subdir>/<file>_mask.png`. So the **`_mask.png` suffix is
  official**, and masks exist only for anomalous images — for `good` the code
  substitutes a zero array.
- `train/good/` is **TBD**. The official page does not print the layout and the
  evaluation code never reads the training split, so I have not verified it from
  an official source. It is the layout the whole literature assumes, and the
  page does say training images are defect-free, but **confirm it against the
  archive on first download** rather than trusting this line.
- Masks are PNG, read via `PIL.Image.open`, and the code derives image labels as
  `int(np.any(x > 0))` **[code]** — i.e. **any non-zero pixel means anomalous**,
  so masks are not assumed to be strictly {0, 255}.
- Anomaly maps for the official scorer must be `.tiff`/`.tif`, real-valued, at
  original image size **[code]**.

### 1.5 Confirming the pre-registered DEV / HELD-OUT split

Plan §2.3 pre-registers the split by a documented rule. I re-derived it from the
official category names above and **it reproduces exactly**:

> Partition into 5 textures and 10 objects, sort each group alphabetically,
> assign alternately starting with DEV.

| Group | DEV | HELD-OUT |
|---|---|---|
| Textures | `carpet`, `leather`, `wood` | `grid`, `tile` |
| Objects | `bottle`, `capsule`, `metal_nut`, `screw`, `transistor` | `cable`, `hazelnut`, `pill`, `toothbrush`, `zipper` |

Checks, all passing: all 15 categories covered exactly once; every name matches
the official `OBJECT_NAMES` strings; DEV = 8, HELD-OUT = 7.

What the split implies, from Table 1:

| Half | n | Train imgs | Test good | Test defective | Test total | Defect groups | Single-channel |
|---|---:|---:|---:|---:|---:|---:|---|
| DEV | 8 | 1,953 | 245 | 665 | 910 | 36 | `screw` |
| HELD-OUT | 7 | 1,676 | 222 | 593 | 815 | 37 | `grid`, `zipper` |

The two halves are close in test size (910 vs 815) and near-identical in defect
groups (36 vs 37), which is a useful accident of the rule — it was not designed
for balance. The *difficulty* skew recorded in
[ADR-004](decisions.md#adr-004--devheld-out-difficulty-skew-accepted-as-pre-registered)
stands unchanged: DEV holds `capsule`, `screw` and `transistor`.

### 1.6 Download, size and integrity

- **Mechanism:** a form on the official page ("Fill in the form") **[page]**.
  There is no anonymous direct link advertised.
- **Archive:** `mvtec_anomaly_detection.tar.xz`, served at
  `https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz`
  (the URL the headers below were read from). The server does not enforce the
  form; MVTec's terms must still be accepted on the page before downloading.
  `scripts/fetch_mvtec.py` (Kaggle only) refuses to run without that
  confirmation. Headers re-read 2026-12-23 with a HEAD request: unchanged.
  The server refuses Python's default `Python-urllib/3.x` User-Agent with
  HTTP 403 (seen on Kaggle and reproduced locally, 2026-12-27). With the
  fetch's own User-Agent (`fsad.data.fetch.USER_AGENT`) a HEAD returned 200,
  with the same size and ETag (issue #9).
- **Size: 5,264,982,680 bytes = 4.90 GiB (5.26 GB)** **[header]**
- **Last-Modified:** Fri, 27 Nov 2026 14:07:04 GMT **[header]**
- **ETag:** `eefca59f2cede9c3fc5b6befbfec275e` **[header]**

**No checksum is published on the page.** But the ETag above is a usable stand-in,
and I verified *why* rather than assuming: `mvtec_ad_evaluation.tar.xz` is served
with ETag `606fd917a433add8cf40ddfcf003d641`, and the MD5 of the file I actually
downloaded is `606fd917a433add8cf40ddfcf003d641` — identical. This host serves
**ETag = MD5** for single-part objects, and the dataset ETag has no `-N`
multipart suffix, so it should equal the archive's MD5.

> Treat this as a **strong hint, not an official checksum**: it is MVTec's CDN
> behaviour, not a published guarantee, and it will change if they re-upload.
> Re-read the live ETag at download time and compare against the file you got.

### 1.7 Metric detail from the official scorer

The official `evaluate_experiment.py` defaults `pro_integration_limit` to **0.3**
**[code]**. This is the AUPRO convention the literature reports, and it is the
value our implementation must match — recorded here because it is a property of
the dataset's tooling, not of our plan. Image-level AUROC in the official scorer
is computed with `scoring_function=np.max` over the anomaly map **[code]**, i.e.
max-pooling the pixel scores.

The evaluation code is licensed separately from the data: **BSD-3-Clause-style,
"Copyright 2022 MVTec Software GmbH"** **[code]**, which is permissive. Only the
*data* is CC BY-NC-SA.

---

## 2. VisA — frozen transfer dataset

- **Official repo:** https://github.com/amazon-science/spot-diff
- **Paper:** Zou, Jeong, Pemula, Zhang, Dabeer, *SPot-the-Difference
  Self-Supervised Pre-training for Anomaly Detection and Segmentation*, ECCV
  2022, [arXiv:2207.14315](https://arxiv.org/abs/2207.14315).
- **Download:** `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar`

### 2.1 Scale and licence

**10,821 images: 9,621 normal and 1,200 anomalous, across 12 objects** **[page,
paper abstract]**. I confirmed the total independently: each official split CSV
has exactly 10,821 data rows **[csv]**.

**Licence is materially better than MVTec's for a public repo:**

- **Data: CC BY 4.0** — the repo ships `LICENSE-DATASET` containing the
  Attribution 4.0 International text, and the README states "The data is
  released under the CC BY 4.0 license."
- **Code: Apache-2.0** (`LICENSE`).

CC BY 4.0 has **no NonCommercial and no ShareAlike clause**. Attribution,
a licence link, and an indication of modifications are required.

### 2.2 Per-category counts

Normal / anomalous / anomaly-class counts and object type as published in the
official README table:

| Object | Dir name | # normal | # anomaly | # anomaly classes | Object type |
|---|---|---:|---:|---:|---|
| PCB1 | `pcb1` | 1,004 | 100 | 4 | Complex structure |
| PCB2 | `pcb2` | 1,001 | 100 | 4 | Complex structure |
| PCB3 | `pcb3` | 1,006 | 100 | 4 | Complex structure |
| PCB4 | `pcb4` | 1,005 | 100 | 7 | Complex structure |
| Capsules | `capsules` | 602 | 100 | 5 | Multiple instances |
| Candles | `candle` | 1,000 | 100 | 8 | Multiple instances |
| Macaroni1 | `macaroni1` | 1,000 | 100 | 7 | Multiple instances |
| Macaroni2 | `macaroni2` | 1,000 | 100 | 7 | Multiple instances |
| Cashew | `cashew` | 500 | 100 | 9 | Single instance |
| Chewing gum | `chewinggum` | 503 | 100 | 6 | Single instance |
| Fryum | `fryum` | 500 | 100 | 8 | Single instance |
| Pipe fryum | `pipe_fryum` | 500 | 100 | 9 | Single instance |
| **Total** | | **9,621** | **1,200** | — | |

**Every object has exactly 100 anomalous images.** Normal counts vary 500–1,006.

**Per-category image resolution: TBD.** The abstract says only "high-resolution
color images"; the README gives no resolutions and the paper PDF exceeded the
fetch size limit. Do not quote a resolution for VisA until it is measured from
the archive.

### 2.3 Exact directory names — read from the official split files

The README's table uses *display* names ("Candles", "Macaronis1", "Chewing gum")
that are **not** the directory names. The authoritative names are in the
`object` column of the official CSVs **[csv]**:

```
candle  capsules  cashew  chewinggum  fryum  macaroni1
macaroni2  pcb1  pcb2  pcb3  pcb4  pipe_fryum
```

Three traps worth naming, because each would silently break a config:

1. **`candle` is singular**, though the table says "Candles".
2. **`macaroni1` / `macaroni2`**, though the table says "Macaronis1/2".
3. **`chewinggum` has no space or underscore**, unlike `pipe_fryum` which does.

Image files use an **uppercase `.JPG` extension** — all 10,821 rows, with no
lowercase variant **[csv]**. A glob for `*.jpg` finds nothing on a
case-sensitive filesystem. Masks are `.png`.

### 2.4 Folder structure as distributed

The raw archive is **not** in MVTec layout and has **no train/test split on
disk** — the split exists only in the CSVs:

```
VisA/
└── <category>/
    ├── Data/
    │   ├── Images/
    │   │   ├── Anomaly/     000.JPG, 001.JPG, ...
    │   │   └── Normal/      0000.JPG, ...
    │   └── Masks/
    │       └── Anomaly/     000.png, ...
    └── image_anno.csv
```

Masks exist only for anomalous images — "masks for normal images are not stored
to save space" (README). The raw masks are **multi-class**; the repo ships
`utils/id2class.py` for the class mapping.

The repo's `utils/prepare_data.py` reorganises this into MVTec layout:

```
VisA_pytorch/
└── 1cls/
    └── <category>/
        ├── train/good/
        ├── test/good/
        ├── test/bad/
        └── ground_truth/
```

and **re-indexes masks to binary, 0 = normal and 255 = anomaly** (README).
Invocation, verbatim from the README:

```
python ./utils/prepare_data.py --split-type 1cls --data-folder ./VisA \
       --save-folder ./VisA_pytorch --split-file ./split_csv/1cls.csv
```

Note the README links `prepare_data.py` to `github.com/amazon-research/spot-diff`
while the live repo is `amazon-science/spot-diff` — the former appears stale.

### 2.5 The split CSVs — and which split the few-shot literature uses

Three files live in `split_csv/`. All three have the same five columns —
`object,split,label,image,mask` — and all three contain **all 10,821 images**;
they differ only in how rows are assigned to `train` / `test` **[csv]**.

I computed the assignments directly from the files:

| Split file | Train normal | Train anomalous | Test normal | Test anomalous |
|---|---:|---:|---:|---:|
| `1cls.csv` | 8,659 | **0** | 962 | 1,200 |
| `2cls_highshot.csv` | 5,773 | 720 | 3,848 | 480 |
| `2cls_fewshot.csv` | 1,924 | 240 | 7,697 | 960 |

> **`1cls.csv` is the split to use, and the one the few-shot anomaly-detection
> literature treats as standard.** It is the only one whose training split is
> **100% normal** (8,659 normal, zero anomalous). Few-shot methods do not train
> on it — they sample k support images from it — but it is the split that makes
> `train/` a legitimate support pool at all.

> **Do not be misled by the name `2cls_fewshot.csv`.** Despite "fewshot", it is
> Amazon's *supervised* two-class setting: it puts **240 anomalous images into
> the training split** (20 per category). Using it would breach rule 2 of
> [CLAUDE.md](../CLAUDE.md) and plan §2.1, because support images must come only
> from normal training data. The naming collision is a real hazard for anyone
> reproducing few-shot work, and our loader should **refuse** any split file
> whose train partition contains a row labelled `anomaly`.

Per-category `1cls` assignment, computed from the file **[csv]**:

| Dir name | Train (normal) | Test normal | Test anomalous | Masks |
|---|---:|---:|---:|---:|
| `candle` | 900 | 100 | 100 | 100 |
| `capsules` | 542 | 60 | 100 | 100 |
| `cashew` | 450 | 50 | 100 | 100 |
| `chewinggum` | 453 | 50 | 100 | 100 |
| `fryum` | 450 | 50 | 100 | 100 |
| `macaroni1` | 900 | 100 | 100 | 100 |
| `macaroni2` | 900 | 100 | 100 | 100 |
| `pcb1` | 904 | 100 | 100 | 100 |
| `pcb2` | 901 | 100 | 100 | 100 |
| `pcb3` | 905 | 101 | 100 | 100 |
| `pcb4` | 904 | 101 | 100 | 100 |
| `pipe_fryum` | 450 | 50 | 100 | 100 |
| **Total** | **8,659** | **962** | **1,200** | **1,200** |

Exactly 1,200 mask paths are non-empty — one per anomalous image, across all
three splits. The smallest support pool is `cashew` / `fryum` / `pipe_fryum`
at 450 training images, still far above MVTec's `toothbrush` at 60.

### 2.6 Download size and integrity

- **Size: 1,929,840,640 bytes = 1.80 GiB (1.93 GB)** **[header]**
- **Last-Modified:** Thu, 22 Sep 2022 19:23:39 GMT **[header]**
- **ETag:** `05c830591a1172938cb714895c9e0cfb-113` **[header]**

**No official checksum is published, and the ETag is not one.** The `-113`
suffix marks a 113-part multipart S3 upload, whose ETag is a digest of part
digests, not the file's MD5. Verify VisA by **content** (§5), not by hash.

---

## 3. MVTec LOCO AD — stretch only

Per [ADR-005](decisions.md#adr-005--mvtec-loco-and-mvtec-ad-2-are-stretch-only),
outside the critical path. Recorded for completeness.

- **Page:** https://www.mvtec.com/company/research/datasets/mvtec-loco
- **Paper:** Bergmann, Batzner, Fauser, Sattlegger, Steger, *Beyond Dents and
  Scratches: Logical Constraints in Unsupervised Anomaly Detection and
  Localization*, IJCV 2022, doi
  [10.1007/s11263-022-01578-9](https://doi.org/10.1007/s11263-022-01578-9)
  (login-gated; not read). No arXiv ID is given.
- **Scale: 3,644 images, 5 categories** **[page]**. The page does not name the
  categories; the official evaluation code does **[code]**:
  `breakfast_box`, `juice_bottle`, `pushpins`, `screw_bag`, `splicing_connectors`.
- **Two anomaly kinds [page]:** *structural* ("scratches, dents, or
  contaminations") and *logical* ("a permissible object being present in an
  invalid location or a required object not being present at all"). The official
  scorer prints structural and logical results in separate tables **[code]**.
- **Metric: AU-sPRO**, not AUPRO. The scorer reads a **per-category
  `defects_config.json`** from `<dataset_base_dir>/<object_name>/defects_config.json`
  and builds saturation thresholds from it **[code]**. Integration limits
  evaluated are `MAX_FPRS = [0.01, 0.05, 0.1, 0.3, 1.0]` **[code]** — note 0.3
  appears, but so do four others, and LOCO results are routinely quoted at a
  different limit than MVTec AD's.
- **Validation split: TBD.** The page does not mention one and the scorer reads
  only `test`. Confirm from the archive before relying on it.
- **Archive:** 6,126,996,224 bytes = **5.71 GiB** **[header]**; ETag
  `18e6d9e8af9c822b8ecc9b208e0c4d3b-12` is multipart, so not an MD5.
- **Licence: CC BY-NC-SA 4.0** **[page]**, same as MVTec AD.

The per-category image counts are **TBD** — they are in the login-gated paper.

---

## 4. MVTec AD 2 — stretch only

- **Page:** https://www.mvtec.com/company/research/datasets/mvtec-ad-2
- **Paper:** Heckler-Kram, Neudeck, Scheler, König, Steger, *The MVTec AD 2
  Dataset: Advanced Scenarios for Unsupervised Anomaly Detection*, IJCV 134(4),
  2026, doi [10.1007/s11263-026-02743-0](https://doi.org/10.1007/s11263-026-02743-0).
- **Scale:** "eight new anomaly detection scenarios with more than 8,000
  high-resolution images in total" **[page]**.
- **Scenario names**, from the official dataset class **[code]**: `can`,
  `fabric`, `fruit_jelly`, `rice`, `sheet_metal`, `vial`, `wallplugs`, `walnuts`.
- **Splits**, from the same code **[code]**: `train`, `validation`,
  `test_public`, `test_private`, `test_private_mixed`. Ground truth is returned
  only for `test_public`; for the two private splits the loader returns `None`.
- **Evaluation of the private splits is only possible via MVTec's server**
  **[page]**: https://benchmark.mvtec.com/
- **Licence: CC BY-NC-SA 4.0** **[page]**.
- **Archive: 32,739,596,982 bytes = 30.49 GiB** **[header]**.

> That size is on its own close to decisive for a Kaggle-based project, and it
> strengthens [ADR-005](decisions.md#adr-005--mvtec-loco-and-mvtec-ad-2-are-stretch-only)
> beyond the reasons recorded there: **30.5 GiB exceeds the working disk a
> Kaggle notebook session can rely on**, before any feature cache. MVTec AD 2
> would need a different compute arrangement, not merely spare weeks.

---

## 5. Licence consequences for a **public** repository

This repo is public, which makes the MVTec/VisA licence difference consequential
rather than academic. Rule 5 of [CLAUDE.md](../CLAUDE.md) already forbids
committing datasets; this section is about everything *else* a public repo emits.

### 5.1 The two regimes

| | MVTec AD / LOCO / AD 2 | VisA |
|---|---|---|
| Licence | **CC BY-NC-SA 4.0** | **CC BY 4.0** |
| Attribution | Required | Required |
| Commercial use | **Forbidden** | Allowed |
| ShareAlike on adaptations | **Required** | Not required |
| Redistribute the images | Allowed only under the same terms | Allowed with attribution |

MVTec states it plainly: "In particular, it is not allowed to use the dataset
for commercial purposes" **[page]**, and invites contact when in doubt.

### 5.2 What we may do, per surface

**README and report figures.**
Showing a *small* number of sample and qualitative-heatmap images is standard
practice and is what the attribution clause contemplates. The decision for this
project:

- Show **at most 2–3 images per dataset**, only where they carry explanatory
  weight (one normal/anomalous pair, one heatmap overlay).
- Caption every one with dataset name, the paper citation, the licence name, and
  a link to the licence deed.
- Mark heatmap overlays as **adaptations**, since the licence requires indicating
  modification.
- Keep them under a single clearly-named directory (e.g. `docs/figures/`) with a
  `README` restating the licence, rather than scattered.

**The ShareAlike trap.** A heatmap overlay built on an MVTec image is plausibly
*Adapted Material*, and CC BY-NC-SA 4.0 requires adaptations to carry the same
or a compatible licence. Our code is MIT. These do not merge: **a CC BY-NC-SA
figure cannot be relicensed MIT, and MIT cannot be imposed on it.** The resolution
is not to pretend the conflict away but to split the licensing explicitly:

> The repository's **code** is MIT. Figures derived from MVTec data are **CC
> BY-NC-SA 4.0**, attributed to MVTec, and are not covered by the MIT grant.

This belongs in the README's licence section, stated once and plainly. It costs
nothing and it is the honest description of what is in the tree.

**Demo app (Streamlit / FastAPI).**
- **Do not ship dataset images inside the app.** Let the user point at their own
  `DATA_ROOT`, and have the app show an explanatory placeholder when it is
  unset — which also keeps the app runnable by someone without the data.
- A free, public portfolio demo is **non-commercial** on any ordinary reading.
  Putting the same demo behind a paid tier, or inside a product pitch, would not
  be. Keep it free and uncommercial.
- VisA images *may* legitimately be bundled, since CC BY 4.0 permits
  redistribution with attribution. **Even so, don't** — it bloats the image and
  invites someone to copy the pattern for MVTec, where it is not allowed. One
  rule, uniformly applied, is safer than two.

**Docker image.**
- **Never bake any dataset into the image.** A published image containing MVTec
  images is redistribution under NC + SA terms, from a registry, to anyone —
  the clearest licence breach available to us.
- Mount data at run time via `DATA_ROOT`, exactly as rule 5 already requires.
- Document the expected mount in the image's README so the image is usable
  without guessing.

### 5.3 Attribution text to reuse

For MVTec AD, cite the CVPR 2019 paper (and the IJCV 2021 extension where a
journal reference is wanted) and state CC BY-NC-SA 4.0 with a link to
`https://creativecommons.org/licenses/by-nc-sa/4.0/`. For VisA, cite the ECCV
2022 paper and state CC BY 4.0 with a link to
`https://creativecommons.org/licenses/by/4.0/`. The official MVTec page asks
that scientific work cite the paper; the CC licences require the licence
reference and notice of modification.

---

## 6. Getting the data onto Kaggle

### 6.1 Recommended route — official download, private Kaggle Dataset

1. Fill in the form on each official page and download the archive locally.
2. Verify integrity (§6.3) **before** uploading.
3. Create a **private** Kaggle Dataset and upload the archive or the extracted
   tree. Attach it to the notebook.

Private upload is the licence-safe route: it is not redistribution to the public,
it keeps the NC and SA obligations contained, and it survives a mirror being
deleted. **Keep it private** — a public Kaggle Dataset of MVTec images is
redistribution, and must then carry CC BY-NC-SA terms and full attribution.

Practical notes: Kaggle Datasets have a per-dataset size cap and notebook working
disk is finite, so **upload MVTec AD (4.90 GiB) and VisA (1.80 GiB) as separate
datasets**, not one. Together they are ~6.7 GiB before any feature cache, which
is why plan §5 caches features per category rather than globally.

### 6.2 Community copies — usable, but verify and check the licence

Several re-uploads exist. Their sizes corroborate the official figures, which is
itself mild evidence they are complete:

| Dataset | Kaggle slug | Note |
|---|---|---|
| MVTec AD | [`ipythonx/mvtec-ad`](https://www.kaggle.com/datasets/ipythonx/mvtec-ad) | ~5.27 GB, states CC BY-NC-SA 4.0 and asks for the CVPR 2019 citation — the most consistent with the original terms |
| MVTec AD | [`thtuan/mvtecad-mvtec-anomaly-detection`](https://www.kaggle.com/datasets/thtuan/mvtecad-mvtec-anomaly-detection) | Extracted 15-category tree |
| MVTec AD | [`zaidenthiha/mvtec-ad-dataset`](https://www.kaggle.com/datasets/zaidenthiha/mvtec-ad-dataset) | ~5.26 GB `.tar.xz`, but **labelled MIT** |
| VisA | [`ess1004/visa-anomaly-detection`](https://www.kaggle.com/datasets/ess1004/visa-anomaly-detection) | ~1.92 GB, category folders plus `split_csv/` |
| VisA | [`tensura3607/amazon-visa-anomaly`](https://www.kaggle.com/datasets/tensura3607/amazon-visa-anomaly) | States CC BY 4.0, credits the original authors |
| MVTec AD 2 | [`zaidenthiha/mvtec-ad-2-dataset`](https://www.kaggle.com/datasets/zaidenthiha/mvtec-ad-2-dataset) | ~32.74 GB |

> **One of these is mislabelled.** `zaidenthiha/mvtec-ad-dataset` is listed as
> **MIT**, which contradicts MVTec's CC BY-NC-SA 4.0. A re-uploader cannot
> relicense someone else's data, so the MIT label is simply wrong, and relying on
> it would mean relying on a permission its uploader had no power to give. **The
> upstream licence governs regardless of what a mirror says.** Prefer
> `ipythonx/mvtec-ad`, which reproduces the correct terms.

A mirror whose *size* matches the official archive is reassuring but not
sufficient: it says nothing about whether categories were dropped, masks omitted,
or images re-encoded. Run §6.3 either way.

### 6.3 Verifying a copy is complete and unmodified

Checks ordered cheapest-first; a loader should assert these before any run and
the result should be written next to the run.

**Both datasets — structural assertions**

1. **Category directories** match the official name lists in §1.3 and §2.3
   exactly — same count, same spelling, nothing extra.
2. **Per-category file counts** match the tables in §1.2 and §2.5 exactly. This
   is the single most informative check: it catches dropped categories, dropped
   defect types, and truncated extraction, and both tables come from official
   sources.
3. **Mask counts.** VisA: exactly **1,200** masks, 100 per category. MVTec AD:
   one `<id>_mask.png` per anomalous test image and **none** for `test/good`.
4. **Extensions.** VisA images are uppercase **`.JPG`**; masks are `.png`. MVTec
   is `.png` throughout. A copy that has silently re-encoded to lowercase `.jpg`
   has been modified.
5. **Mask/image pairing**: every anomalous image resolves to exactly one mask of
   identical pixel dimensions.

**MVTec AD — hash**

6. Compare the archive's MD5 against the **live ETag** read at download time
   (§1.6). Equality is strong evidence of a byte-identical official archive.
   Because this relies on CDN behaviour rather than a published checksum, record
   both the ETag and the computed MD5 in the provenance file, so a future reader
   can tell which was checked.

**VisA — content, since no usable hash exists**

7. Re-derive the split from `split_csv/1cls.csv` and assert the totals in §2.5
   (8,659 / 0 / 962 / 1,200). The CSVs reference images by relative path, so this
   doubles as an existence check on every one of the 10,821 files.
8. Assert **zero rows with `split == train` and `label == anomaly`** — the guard
   described in §2.5, which also catches a copy whose `split_csv/` was swapped
   for `2cls_fewshot.csv`.

**Image-level integrity (optional, costlier)**

9. For MVTec, spot-check that each category's images have the side length given
   in §1.2, and that `grid`, `screw`, `zipper` are single-channel. A copy that
   has normalised everything to 3-channel RGB is modified — harmless for us,
   since we triplicate anyway, but it must be *recorded*, not discovered later.

Per rule 1 of [CLAUDE.md](../CLAUDE.md), whichever copy is used — official or
mirror, with its slug and version — is recorded in the provenance of every
results file, alongside the config, seed and commit hash. A number measured
against an unverified mirror is not a number we can defend.

---

## 7. Open items

| Item | Status |
|---|---|
| MVTec AD `train/good/` layout | **TBD** — not in the official page or scorer; confirm from the archive |
| VisA per-category resolutions | **TBD** — paper PDF exceeded the fetch limit |
| MVTec LOCO per-category counts | **TBD** — in the login-gated IJCV paper |
| MVTec LOCO validation split | **TBD** — not mentioned on the page; scorer reads only `test` |
| MVTec AD per-category counts, IJCV version | Using **CVPR 2019** Table 1; the IJCV extension was unreadable. Re-check if the two disagree |

None blocks Phase 2: every name, count and licence needed to write the loaders
and the DEV/HELD-OUT split is verified above. The TBDs are confirmations to make
on first download, not unknowns that change the design.
