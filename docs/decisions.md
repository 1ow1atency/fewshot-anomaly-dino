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
built on it without a decision. ADR-001 to ADR-018 are Decided; where one was
first drafted as a proposal, its status line says so. ADR-015 was approved on
2026-12-23; ADR-016 on 2026-12-27; ADR-017 and ADR-018 on 2027-01-01. **As of 2027-01-01 every
entry is Decided.**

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
| ADR-010 | Pixel metrics are computed at native ground-truth resolution | **Decided** |
| ADR-011 | How a seed becomes a support set (amended 2026-12-23: AnomalyDINO slice for sanity checks only) | **Decided** |
| ADR-012 | Committed manifests; dirty-tree output never backs a reported result | **Decided** |
| ADR-013 | Backbone weights: sources, pins and licences | **Decided** |
| ADR-014 | Patch-kNN conventions, augmentation, and deviations from AnomalyDINO / PatchCore | **Decided** |
| ADR-015 | Sweep outputs are committed; one sweep directory, one commit; resume rules | **Decided** |
| ADR-016 | MVTec AD moves between Kaggle notebooks as one verified archive (500-file output limit) | **Decided** |
| ADR-017 | A notebook 02 session saves one verified, cumulative archive of its outputs | **Decided** |
| ADR-018 | The float16 feature cache stays the default (decided after the precision check) | **Decided** |

---

## ADR-018 — The float16 feature cache stays the default

**Status: Decided** (Ali Ekram, 2027-01-01, in the review of PR #17).

**No acceptance criterion was pre-registered for this decision, and it was
taken after seeing the precision-check results.** ADR-014 item 9 planned the
check and said what to record: the float16-vs-float32 difference in per-image
scores and in the metrics. It set no threshold. Research plan §5.4 and
`sweeps/precision_check.yaml` set none either.

**Decision.** `features.cache_dtype: float16` stays the default (research plan
§5.4, ADR-014 item 9).

**The evidence.**
[results/reports/precision_check.md](../results/reports/precision_check.md),
written by `scripts/compare_precision.py` from the precision-check run:
- tag `run-precision-2027-01-01`, commit `7f54333`, 2026-12-31, Kaggle T4;
- 15 float32/float16 pairs on screw, with k ∈ {1, 2, 4, 8, 16} and seeds
  1000–1002.

Largest absolute difference, float16 − float32:

| Metric | 0–1 scale | AUROC points |
|---|---:|---:|
| image AUROC | 0.000204960 | 0.0205 |
| pixel AUROC | 0.000000798 | 0.0000798 |
| AUPRO | 0.000003544 | 0.000354 |

The image AUROC difference occurs in one pair only (k = 4, seed 1000). It
equals 1/(119 × 41): one anomalous–normal pair of test images changed order.
The other 14 pairs are identical. The largest per-image score difference is
0.000027342. No value was undefined.

**Justification.** The yardstick is δ = 0.5 image-AUROC points (ADR-006),
pre-registered as the smallest difference that counts as meaningful in this
project. It was set for comparing support-selection strategies, and it is used
here, after the fact, as a scale for "meaningful".
- **Image AUROC:** the largest difference, 0.0205 points, is about 24 times
  below δ (0.5 / 0.0205 = 24.4).
- **Pixel AUROC and AUPRO:** their differences are smaller still.

So the float16 cache does not change any result at a scale this project would
report as a difference. float16 stores each value in 2 bytes instead of 4,
so the cache takes half the disk and memory.

**What it commits us to.**
- **Cache dtype:** experiments use the float16 cache. The float32 config
  (`configs/fewshot/dinov2_vits14_448_float32.yaml`) stays for checks only.
- **Scope of the evidence:** one category, at 448, with DINOv2 ViT-S/14.
  - Other backbones and resolutions have not been checked.
  - If the plan adds one whose features may behave differently in float16, a
    precision check on it is cheap and should come first.
  - That check's criterion should be written down before it runs.

---

## ADR-017 — A notebook 02 session saves one verified, cumulative archive

**Status: Decided** (Ali Ekram, 2027-01-01, in the review of PR #14). Drafted
by Claude for issue #13.

**What forced it.**

- **The 500-file limit.** Kaggle keeps at most 500 files of a notebook's saved
  output and drops the rest without an error (ADR-016). Notebook 02 saved its
  whole clone (117 tracked files) plus a config and a results file per run.
  Stage B (225 runs) would have passed the limit on those alone, with at least
  567 files. Stage A was close, with at least 357 before manifests.
- **Resume depended on that output.** A sweep resumed by reading the saved
  tree, so a silently cut output would have broken both the results and the
  resume.
- **Sessions die.** A session can also be killed at the 12-hour limit, or stop
  at a failing step. Anything not yet saved is then lost.

**Decision.**

1. **One file of output.** Notebook 02 clones into `/tmp` and saves only
   `/kaggle/working/<sweep>_outputs.tar.gz`. That file holds every non-hidden
   file under `results/sweeps/<name>/` and `results/manifests/`. The number of
   output files no longer depends on the number of runs.
2. **One session command.** The notebook's steps run inside one process,
   `kaggle_env.py session`, as the same script calls. The archive is written:
   - during the sweep, when `progress.jsonl` changes, at most once a minute;
   - at the end;
   - on a failing step, SIGTERM or Ctrl-C.

   A killed session should keep everything up to roughly the last finished run.
   A failing notebook cell stops "Run All", so per-cell packing could not
   cover failures.
3. **Cumulative archives.** Each session packs the whole sweep directory,
   including what it restored from the previous session. The latest archive is
   always the complete one, and resuming needs only that single file.
4. **The file list is inside the archive.** The first member,
   `outputs_manifest.json`, lists every file with its size and SHA-256.
   - Each write goes to `.part`, is read back and verified, and only then
     replaces the previous archive. A kill mid-write leaves the previous
     archive intact.
   - Restore refuses a truncated or corrupt stream, or a missing, extra,
     changed or out-of-place file, before copying anything. Nothing is ever
     overwritten.
   - A separate list file could fall out of step with the archive if a session
     died between the two writes. A list inside the archive cannot.

**What it commits us to.**

- **Results come back through the archive.** `kaggle_env.py restore --from`
  takes the archive, verifies it, and applies the never-overwrite rule.
- **The PR #12 notebook keeps working.** Its saved clone can still be restored,
  unverified, with a warning. Its scripts and options must keep existing
  (`tests/test_notebooks.py`).
- **Unverified Kaggle behaviour.** Whether Kaggle keeps output from a session
  stopped at the time limit, and whether it unpacks a `.tar.gz` passed in as
  Notebook Output, is not verified. Restore accepts an unpacked archive and
  checks it against the same manifest. The first long run settles both.

---

## ADR-016 — MVTec AD moves between Kaggle notebooks as one verified archive

**Status: Decided** (Ali Ekram, 2026-12-27, in the review of PR #12; approved as
proposed). Drafted by Claude for issue #11.

**What forced it.**

- On 2026-12-27, version 2 of notebook 01 (tag `data-fetch-2026-12-27b`)
  extracted MVTec AD into `/kaggle/working/mvtec_data` and ran without an error.
  The integrity check inside the session passed (`"ok": true`).
- When a dataset was being created from that version's output, Kaggle's dialog
  showed `mvtec_data (218.95 MB, 500 files)`. The dataset was not created.
- Kaggle keeps **at most 500 files** of a notebook's saved output and drops the
  rest without an error. MVTec AD has over 5,000 images and masks.
- The in-session check could not see this: the files are lost when the output is
  saved, after the session.

That dataset is unusable.

**Decision.**

1. **The saved form of the dataset is the official archive,**
   `mvtec_anomaly_detection.tar.xz`, one file. The extracted tree is never saved
   as notebook output.
2. **Notebook 01 verifies before it saves.**
   - It downloads into scratch (`/tmp`) and keeps the archive (`--keep-archive`).
   - It checks the server headers and the archive MD5, as before.
   - It extracts into scratch and runs the full integrity check: every count and
     every image header.
   - Only then does `scripts/stage_mvtec.py save-archive` move the archive into
     `/kaggle/working`, re-checking size and MD5 there. It refuses unless the
     integrity report passed and covers all 15 categories.
   - The output is the archive plus four JSON reports.
3. **Notebook 02 stages the data in every session** with
   `scripts/stage_mvtec.py prepare` (`fsad.data.stage.stage_mvtec`), before
   `DATA_ROOT` is set:
   - find the archive under `/kaggle/input` (more than one copy is an error);
   - check its size and MD5 against [datasets.md](datasets.md) §1.6;
   - read it to the end, which measures the unpacked size and refuses a
     truncated or corrupt archive;
   - check free disk for that size plus 512 MiB headroom, and refuse if there is
     not enough;
   - extract into scratch (`/tmp/mvtec_data`);
   - run the full integrity check.

   A report is written into the sweep's `environment/` folder, even on failure.
4. **An already-extracted tree is accepted, with a stated weakness.** If Kaggle
   unpacks the archive inside the dataset, there is no archive to hash.
   - Notebook 02 then accepts exactly one extracted tree and symlinks it into
     place, without copying it.
   - It gets the same full integrity check.
   - The report records `source: extracted_tree` and that no MD5 was possible.
   - When both an archive and a tree are present, the archive is used.

**What it commits us to.**

- **Staging time.** Every notebook 02 session spends time on staging: one MD5
  pass, two decompression passes and one image-header pass. This has not been
  measured on Kaggle yet.
- **Disk.** Notebook 02 needs about the unpacked size of MVTec AD free on `/tmp`,
  next to the feature cache. The sweep's dry run checks the cache against the
  space left after staging.
- **Weaker evidence for a tree.** An extracted tree is verified by counts and
  image headers, not by hash. This is weaker evidence than the archive's MD5,
  and it is reported as such.
- **Unverified Kaggle behaviour.** Whether Kaggle unpacks a `.tar.xz` in a
  dataset, and whether a 5.26 GB single output file is accepted, are not
  verified. The first run settles both.
- **The same limit applies to notebook 02's output.** It saves the whole clone
  plus a config and a results file per run. Counted on 2026-12-27:
  - **stage B:** at least 117 + 450 = 567 files, before manifests;
  - **stage A:** at least 357.

  That must be fixed before the sanity sweeps run on Kaggle. It is outside this
  decision ([kaggle_workflow.md](kaggle_workflow.md) §5).

**Alternatives considered.**

- **Save the tree as several outputs or datasets of under 500 files each.**
  Many datasets to attach, and nothing hashable to verify.
- **Download from MVTec in every notebook 02 session.** That is 5.26 GB per
  session from MVTec's server, and it makes every sweep depend on that server
  being up.
- **Repack the tree into our own archive.** That would add a file nobody else
  can verify. The official archive has a recorded size and ETag/MD5.

---

## ADR-015 — Sweep outputs are committed; one sweep directory, one commit

**Status: Decided** (Ali Ekram, 2026-12-23, in the review of PR #8; approved as
proposed). Drafted by Claude with the sweep runner in Phase 4b.

**Decision.**

- **Clean sweep outputs are committed.** Two kinds of output are tracked by git:
  - **`results/sweeps/<name>/`:**
    - `sweep.json`;
    - the generated per-run configs;
    - one results JSON per run;
    - `progress.jsonl`;
    - one `environment/<utc>.json` per Kaggle session.
  - **`results/reports/`:** the sanity comparison reports and their
    machine-readable verdicts (`<sweep>.json`), which gate a later stage
    (`requires_passed`).

  These are small text files. They are the evidence that rule 1 of
  [CLAUDE.md](../CLAUDE.md) asks for.
- **Exploratory output is never committed.** It goes to `<name>-exploratory/`
  and `*-exploratory*` reports, which `.gitignore` excludes. The paths are
  chosen by `--exploratory` alone, so the two kinds can never share a file.
- **Large or duplicate output stays ignored.** Feature caches, fitted scorers
  and the MLflow store (`results/mlflow`) are not tracked.
- **The dirty check ignores these directories.** `git_is_dirty` skips
  `results/sweeps/` and `results/reports/` as well as `results/manifests/`
  (`DIRTY_CHECK_EXCLUDES`). A sweep writes them into the clone while it runs.
  Without the exclusion, the first results file would make every later run of
  the same sweep look dirty. Any other change still counts.
- **One sweep directory holds one sweep definition run at one commit.** The
  following rules apply:
  - `sweep.json` records the sweep file's SHA-256, the commit, the exploratory
    flag and the number of runs. A restart that differs in any of these is
    refused.
  - The runner re-checks the commit before each run. A HEAD that moved mid-sweep
    stops the sweep.
  - Fixing a bug therefore means a new tag and a new sweep name, or moving the
    old directory away after checking it. It never means mixing commits in one
    directory.
- **Resume trusts only files that pass every check.** A run is skipped only if
  its results file matches all of the following:
  - schema version, purpose, dataset, category, k and seed;
  - the generated config's SHA-256;
  - the commit and the exploratory flag;
  - the sweep name and variant.

  The file must also hold an image AUROC. The generated config on disk must
  equal what the sweep generates. A file that fails any check stops the sweep
  and is listed; it is never overwritten.
- **The sweep stops on the first failed run.** A failure in one cell usually
  means a fault that affects the rest. A grid with a hole cannot pass the
  sanity criterion anyway. A fixed rerun resumes where the sweep stopped.
- **Real runs are made at a pushed tag, and results come back by pull request**
  ([kaggle_workflow.md](kaggle_workflow.md)). The notebook refuses a branch
  checkout or a dirty clone (`scripts/kaggle_env.py check-clone`).
- **MLflow is an optional mirror, off by default.** It uses a local SQLite store
  under `results/mlflow`, because MLflow 3.x refuses the plain file store unless
  `MLFLOW_ALLOW_FILE_STORE` is set. The JSON files are the record; MLflow is for
  browsing.

**What forced it.**

- A Kaggle session has a time limit. The full sanity grid (15 categories × 5 k ×
  3 runs = 225 runs) has to survive a restart without redoing or silently mixing
  work.
- Kaggle notebook outputs are neither durable nor reviewable in a pull request.
  ADR-012 already committed manifests for this reason, but its whitelist stopped
  at manifests. This entry extends it to the files that hold the numbers.

**What it commits us to.**

- `results/` grows by a few hundred small JSON and YAML files per sweep.
- A tag is never moved once results exist for it.
- An aggregate over a sweep always names exactly one commit.
- ADR-012's "only manifests" bullet is amended by this entry.

**Alternatives considered.**

- *Keep results only in Kaggle outputs, or in MLflow:* not durable and not
  reviewable, and a reader could not check a number against its file.
- *Allow several commits in one sweep directory and record the commit per run:*
  the aggregate would mix code versions, which is exactly what the dirty-tree
  rule exists to prevent.
- *Skip a failed run and continue:* this saves GPU time when a failure is truly
  local. But it produces a holed grid that reads as nearly done. Stopping makes
  the fault visible at once.

---

## ADR-014 — Patch-kNN conventions and deliberate deviations from AnomalyDINO / PatchCore

**Status: Decided** (approved by Ali Ekram, 2026-12-22, with amendments to
items 1–3 and 9). First proposed by Claude, 2026-12-22. Implemented in the PR
for issue #5. Nothing has been run on real data.

**Context.** The detector follows AnomalyDINO and the WideResNet features follow
PatchCore. Every convention taken from either is cited with file:line, at
pinned commits, in the module that implements it:

- AnomalyDINO `dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0`:
  [`fsad.models.patch_knn`](../src/fsad/models/patch_knn.py),
  [`fsad.features.masking`](../src/fsad/features/masking.py),
  [`fsad.features.policy`](../src/fsad/features/policy.py) and
  [`fsad.features.augment`](../src/fsad/features/augment.py).
- PatchCore `fcaa92f124fb1ad74a7acf56726decd4b27cbcad`:
  [`fsad.features.patchcore`](../src/fsad/features/patchcore.py) and
  [`fsad.features.backbones`](../src/fsad/features/backbones.py).

In a few places we deviate on purpose, or neither codebase settles the right
choice. They are recorded here so they can be quoted correctly whenever our
numbers are set beside published ones.

**Decisions.**

1. **Rotation augmentation of the support set is implemented as AnomalyDINO
   does it, as a config option and a factor of the plan** (amended; the
   proposal had dropped it).
   - *Which rotations.* AnomalyDINO's `augment_image` defaults: 0°, 45°, …,
     315°, eight views per support image, the unrotated one included
     (`src/utils.py:35-43`). The call site passes no angles
     (`src/detection.py:93`).
   - *How.* `rotate_image` is ported unchanged (`src/utils.py:46-50`): OpenCV
     rotation about (w/2, h/2), same frame, bilinear, reflect-101 border. It is
     applied to the decoded image before resizing (`src/detection.py:89-98`).
     The views are not masked (`src/detection.py:102`, `run_anomalydino.py:41`).
   - *Which categories.* `augmentation.rotation` takes `none`, `agnostic` (every
     category; their default, `src/utils.py:164-165,193-194`) or `informed`
     (MVTec AD hazelnut and screw only, `src/utils.py:147-162`; no VisA
     category, `src/utils.py:195-196`).
   - *Data.* Augmented features come only from `train/good` images; the cache
     refuses any other image. They are cached per image, and only for images a
     draw has used.
   - *Plan.* `augmentation on/off` is a factor (research plan §5.2, stage 4c),
     with hypothesis H1d: augmentation may reduce support-draw sensitivity. The
     reference configuration keeps rotation off.
2. **"Masking on" means AnomalyDINO's per-category masking table** (approved as
   proposed). On MVTec AD that is capsule, hazelnut, pill, screw and toothbrush
   (`src/utils.py:129-144`); on VisA it is every category
   (`src/utils.py:190-191`). `detector.masking` takes `anomalydino_table`, `none`
   or `all`. The results file records the policy, the per-category decision and
   the table line it came from. The table policies refuse datasets AnomalyDINO
   has no table for (its fallback for those is a default, not a table,
   `src/utils.py:197-213`), so a third dataset needs an explicit choice.
3. **Both detectors, as a config option** (amended).
   - *Backbone comparison (RQ1c).* WideResNet-50 features go through the same
     detector as DINOv2: cosine distance, k = 1, mean of the top 1%, σ = 4. Only
     the backbone changes (`configs/fewshot/wrn50_256.yaml`, purpose
     `experiment`).
   - *Baseline.* PatchCore-faithful scoring (squared L2, k = 1, maximum, no
     masking, no rotation) is kept as a separate, labelled baseline
     (`configs/fewshot/wrn50_256_patchcore_baseline.yaml`, purpose `baseline`).
   - *Enforcement.* `detector.convention` (`anomalydino`, `patchcore`, `custom`)
     names the scoring convention. The run is refused if the detector fields
     contradict it.
4. **WideResNet input: smaller edge 256, no centre crop.** PatchCore resizes to
   256 and crops 224 (`datasets/mvtec.py:74-79`). The crop discards the border,
   so maps could not be restored to native resolution (ADR-010). Resizing to
   256 keeps PatchCore's feature scale and covers the whole image.
5. **No coreset subsampling of the WRN memory bank.** PatchCore subsamples with
   an approximate greedy coreset, 10% or 1% (`sample_training.sh:10,22`). A
   few-shot bank is small, and a coreset over it would be confounded with the
   support-selection study (RQ2), which compares coreset *selection of support
   images*.
6. **Patch-grid fitting.** We resize both sides to the nearest multiple of the
   patch size (`fsad.data.preprocess`). AnomalyDINO resizes the smaller edge and
   crops the remainder of the other side to a multiple of 14
   (`src/backbones.py:116-121`), then stretches the cropped grid back over the
   full image (`src/utils.py:56`). For MVTec at 448 and 672 (square, multiples
   of 14) the two are identical. For non-square images (VisA), ours keeps the
   map aligned to the image, at the cost of an aspect change of at most half a
   patch.
7. **Smoothing for WRN at native resolution.** σ = 4 native pixels. PatchCore
   applies σ = 4 to its 224-pixel map (`common.py:186-208`), which is a wider
   kernel in native pixels.
8. **Deterministic PCA for masking.** `svd_solver="full"` instead of
   AnomalyDINO's unseeded `"randomized"` (`src/backbones.py:164`); see
   `fsad.features.masking`.
9. **float16 feature cache by default (plan §5.4), with a planned float32
   check** (amended). `features.cache_dtype` is `float16` or `float32`.
   - *Default.* Distances are computed on float16-rounded features upcast to
     float32. Masks are computed from the float32 features before the cast.
   - *Planned check.* The first real run also runs
     `configs/fewshot/dinov2_vits14_448_float32.yaml` (purpose
     `precision_check`) on the same category, k and seed as the reference
     config, and records the float16-vs-float32 difference in per-image scores
     and in the metrics. A test keeps that config identical to the reference
     except for the dtype.
   - *Why a config, not a command-line flag.* The option is a config key rather
     than a command-line flag, because CLAUDE.md §3 makes the YAML the single
     source of truth for a run.
   - *Result* (2026-12-31, tag `run-precision-2027-01-01`, commit `7f54333`;
     [results/reports/precision_check.md](../results/reports/precision_check.md),
     written by `scripts/compare_precision.py`). The run had 15 float32/float16
     pairs on screw, with k ∈ {1, 2, 4, 8, 16} and seeds 1000–1002. Largest
     absolute difference, float16 − float32, on the 0–1 scale:
     - image AUROC: 0.000204960, in one pair (k = 4, seed 1000); the other 14
       pairs are identical. 0.000204960 = 1/(119 × 41): one anomalous–normal
       pair of screw's 119 anomalous and 41 normal test images changed order;
     - pixel AUROC: 0.000000798;
     - AUPRO: 0.000003544;
     - per-image anomaly score: 0.000027342.

     No value was undefined.
   - *No acceptance criterion was pre-registered.* This item said what to
     record, not a threshold, so the result is recorded without a verdict.
     The decision to keep float16 was taken afterwards: **ADR-018**.

**Sanity check** (amended 2026-12-23). Two configs with purpose
`sanity_check` reproduce the setting of AnomalyDINO's published MVTec AD
few-shot table (arXiv 2405.14529v3, Table 2):
`configs/fewshot/anomalydino_default.yaml` for its "AnomalyDINO-S (448)" rows
and `anomalydino_default_672.yaml` for its "AnomalyDINO-S (672)" rows. They are
not cells of the plan. Each part of the setting was checked against both the
paper and the code at dd35b0f:

| Part of the setting | Paper (v3) | Code / README at dd35b0f | Our configs |
|---|---|---|---|
| Backbone | ViT-S, sec. 4 "Defaults" | `run_anomalydino.py:19` | `dinov2_vits14` |
| Resolution (smaller edge) | 448 and 672, sec. 4 "Defaults"; both rows in Table 2 | default 448, `run_anomalydino.py:25`; both rows in `README.md:96-97` | 448 and 672 (two configs) |
| Rotation | "agnostic", the main paper's focus: sec. 3.2 and sec. 4 "Defaults" | `--preprocess agnostic` default, `run_anomalydino.py:23`; every object rotated, `src/utils.py:164-165` | `rotation: agnostic` |
| Masking | Table 8 (appendix C.1): capsule, hazelnut, pill, screw, toothbrush | `src/utils.py:129-144`, the same five | `masking: anomalydino_table` |
| Support images masked | no | `--mask_ref_images` default False, `run_anomalydino.py:41` | no |
| Distance and image score | cosine; mean of the 1% highest patch distances, sec. 3.1 | `L2_normalized`, `run_anomalydino.py:31`; k = 1, `:33` | `cosine`, `mean_top1p`, k = 1 |
| Shots | k ∈ {1, 2, 4, 8, 16}, sec. 4.1 and Table 2 | `--shots 1 2 4 8 16`, `README.md:53` | `run.k`, one cell per file |
| Runs and support images | 3 runs; first, second, third k train samples, sec. 4 footnote 4 | `--num_seeds 3`, `README.md:53`; slice at `src/detection.py:76` | `support.strategy: anomalydino_slice`, `run.seed` ∈ {0, 1, 2} (ADR-011 amendment) |

**Outcome of the check.** Before this amendment, `anomalydino_default.yaml`
matched the 448 rows in everything but the support images. The 672 rows had no
config, so `anomalydino_default_672.yaml` was added; a test keeps it identical
to the 448 config apart from the resolution. AnomalyDINO publishes the 448
figures twice: in the paper's Table 2 and in the README table at dd35b0f. The
standard deviation of at least the 1-shot 448 entry differs between the two, so
the README table appears to come from separate runs. Both are theirs and
neither is copied here. Our results are **TBD**.

**Cost of 672 (CLAUDE.md §4).** At 672 an MVTec image is a 48 × 48 grid of
384-d features: 3.54 MB in float32. The per-category cache holds every
`train/good` and test image, which is 18.9 GB over all 5,354 MVTec AD images,
against 8.4 GB at 448. The largest memory bank in the grid is
16 images × 8 rotations × 2,304 patches = 294,912 patches. That is 0.45 GB in
float32, and the kNN search is chunked. The cost is justified only because the
published table has a 672 row to compare against. No experiment uses 672.
Running it on Kaggle needs the per-category cache cleared as it goes, or the
disk quota checked first; neither has been verified.

**Remaining differences from their code:**

- **Decoding.** We use PIL, they use OpenCV. Identical for MVTec's PNGs.
- **PCA solver.** See item 8.
- **Short slices.** A slice past the end of the pool is refused, not shortened
  (ADR-011 amendment). It does not arise on MVTec AD for the published grid:
  the largest slice ends at image 48, and the smallest `train/good` pool
  (toothbrush) holds 60.

**Switches for controlled experiments** (added 2026-12-23, before any
sanity run). The two remaining differences that can affect a sanity value can
each be switched to AnomalyDINO's behaviour:

- `features.preprocess.decoder: pil | opencv`;
- `features.masking.pca_solver: full | randomized`, with
  `pca_random_state`, an int required with `randomized`.

Every shipped config keeps `pil` and `full`, and a test enforces this. Both
switches enter the feature-cache fingerprint. They exist only so that a
sanity-check FAIL can be investigated by changing exactly one deviation on DEV
(docs/sanity_check.md, "Explained deviations"). AnomalyDINO's randomized PCA is
unseeded; ours takes a seed so a re-run is identical (CLAUDE.md §3), which
makes it one draw of the same algorithm. They were added before Stage A so that
a controlled experiment runs the same code as the stage it explains.

**Not verified.** AnomalyDINO decodes with OpenCV
(`cv2.imread(..., IMREAD_COLOR)`, then BGR to RGB, `src/detection.py:89,150`).
For VisA's JPEGs the two decoders may differ by a level or so on some pixels.
This has not been measured.

**Commits us to.** Every results JSON embeds its full config and records
`purpose`, the scoring convention, the resolved masking and rotation decisions
with their sources, and the cache dtype. Changing any item after a result is
reported requires a new ADR.

---

## ADR-013 — Backbone weights: sources, pins and licences

**Status: Decided** (approved by Ali Ekram, 2026-12-22). Proposed by Claude,
2026-12-22. The licence facts are recorded from the sources below.

| Backbone | Weights | Source | SHA-256 (measured 2026-12-22) | Licence |
|---|---|---|---|---|
| DINOv2 ViT-S/14 | LVD-142M, `dinov2_vits14_pretrain.pth`, 88,283,115 B | `dl.fbaipublicfiles.com/dinov2/...` via `torch.hub` | `b938bf1b…f60cd9` | **Apache-2.0** |
| DINOv2 ViT-B/14 | LVD-142M, `dinov2_vitb14_pretrain.pth`, 346,378,731 B | as above | `0b8b82f8…fad8c73` | **Apache-2.0** |
| WideResNet-50-2 | ImageNet-1k, torchvision `IMAGENET1K_V1`, `wide_resnet50_2-95faca4d.pth`, 138,223,492 B | `download.pytorch.org/models/...` | `95faca4d…10950b8` | see below |

Full hashes are in [`fsad.features.backbones.WEIGHTS`](../src/fsad/features/backbones.py).

**DINOv2.** "DINOv2 code and model weights are released under the Apache
License 2.0" (facebookresearch/dinov2 `README.md:660` at commit `7764ea0`). The
same README places other weights under the *FAIR Noncommercial Research
License*: XRay-DINO (`:160`) and Cell-DINO (`:757`). We do not use those.

**WideResNet-50-2.** torchvision's code is BSD-3-Clause. On weights, torchvision
says only: "The pre-trained models provided in this library may have their own
licenses or terms and conditions derived from the dataset used for training. It
is your responsibility to determine whether you have permission to use the
models for your use case." (torchvision 0.26.0 package metadata, "Pre-trained
Model License"). These weights were trained on ImageNet-1k, whose terms of
access limit the database to non-commercial research and education. That text
was not re-fetched in this phase; check image-net.org before any commercial use.
Our use, research plus a free non-commercial demo (README licence section), is
within that.

**Decisions.**

- **Pin the code.** DINOv2 is loaded from `torch.hub` at commit
  `7764ea0f912e53c92e82eb78a2a1631e92725fc8`, not `main` as AnomalyDINO does
  (`src/backbones.py:100`), so upstream changes cannot alter a run.
  `skip_validation=True` is needed because torch.hub's fork check only accepts
  branch and tag names.
- **Verify the weights.** After loading, the file in the torch hub cache is
  hashed and compared with the table above. A mismatch raises `WeightsError`.
  The hash is recorded in the feature-cache fingerprint and in every results
  file.
- **Never commit or ship weights.** They download at run time into the torch hub
  cache, outside the repository. `*.pth`/`*.pt` are already git-ignored. No
  weights go into a Docker image. The demo downloads them at start-up, as it
  does no dataset images.

---

## ADR-012 — Committed manifests; dirty-tree output never backs a reported result

**Status: Decided by Ali Ekram, 2026-12-22.** The dirty-tree rule was added the
same day, after review of PR #4. Its "unknown counts as dirty" clause, proposed
by Claude, was approved by Ali Ekram the same day. The rule is repeated in
CLAUDE.md §1.

**Decision.**

1. The support manifest behind any reported result must be committed to the
   repository. `results/manifests/` is tracked by git, whitelisted in
   [.gitignore](../.gitignore); everything else under `results/` stays ignored.
   Manifests must never contain image data: only file names and metadata.
2. **Manifests and results JSONs with `git_dirty: true` may never back a
   reported result.** Dirty-tree runs are allowed only for exploratory or debug
   work, and must be labelled `exploratory: true` in the file they write. The
   aggregation and reporting code refuses inputs with `git_dirty: true` unless
   an explicit exploratory flag is passed, and then labels its own output
   exploratory.

**Context.** Rule 2 of [CLAUDE.md](../CLAUDE.md) requires the seed and the
chosen file names to be written to disk with every run, and
[research_plan.md §2.6](research_plan.md) defines the manifest that holds them.
Until now `results/` was entirely ignored, so the manifests existed only on the
machine that ran the experiment, which for this project is a disposable Kaggle
or Colab session. A reported number whose support set exists only in a deleted
notebook session cannot be audited. With ADR-011's scheme a support set can be
re-derived from its seed, but only if the training pool is identical. The
committed manifest is the record that shows whether it is: it lists the files,
and its `pool_sha256` fingerprints the pool they were drawn from.

**What it commits us to.**

- **Commit with the result.** A number goes into the README, the report or a
  figure only once the manifests behind it are committed. A result without its
  committed manifests is treated like one without a commit hash: it does not
  get written down.
- **No image data, enforced in code.** The manifest schema is closed. The
  sampler (`fsad.data.sampling`) refuses to write a manifest whose fields differ
  from `MANIFEST_FIELDS`, whose values are anything but null, bool, int, str or a
  list of str, or which contains a string longer than 1,024 characters. Tests
  cover each case. This matters for licensing as well as size: MVTec AD is
  CC BY-NC-SA 4.0 and its images are not redistributed here (see
  [datasets.md §5](datasets.md)). Relative file names such as
  `bottle/train/good/000.png` are not image data.
- **Never rewritten.** A committed manifest is not edited or regenerated in
  place. A redraw that agrees with it leaves the file byte-identical. A redraw
  that disagrees raises `ManifestConflictError` (ADR-011), so a mismatch shows
  up as an error, not as a silent overwrite in git history. The one permitted
  replacement is a clean draw replacing an exploratory manifest. The reverse
  never happens, so debug work cannot displace the record behind a result.
- **Clean trees only, enforced at both ends.** A hash from a dirty tree does not
  identify the code that ran, so it fails rule 1 of [CLAUDE.md](../CLAUDE.md)
  in substance even when it is present in form.
  - *At write time*, `fsad.utils.provenance.run_provenance` raises
    `DirtyTreeError` before any compute is spent, unless the caller passes
    `exploratory=True`. The manifest or results file then records
    `git_dirty: true, exploratory: true`. `draw_support` uses it, and every
    future results writer must too.
  - *At report time*, `fsad.eval.aggregate.aggregate_results` /
    `summarise_results` (via `check_provenance`) refuse any record that is
    dirty or labelled exploratory, unless called with `exploratory=True`. Their
    output then carries `exploratory: true`, and that output never goes into the
    README, the report or a figure. Records missing `git_commit`, `git_dirty` or
    `exploratory` are refused even then, because missing provenance makes a
    result unusable, not exploratory.
  - *Unknown counts as dirty.* If cleanliness cannot be checked
    (`git_dirty: null`, e.g. code attached without `.git` and identified only by
    `FSAD_GIT_COMMIT`), the run is treated as dirty. A tree that cannot be shown
    to be clean cannot back a result. In practice the `FSAD_GIT_COMMIT` fallback
    can only produce exploratory output.
  - *The run's own manifests do not make the tree dirty.* `git_is_dirty`
    ignores `results/manifests/`, which a run writes into the repository
    itself. Without this, the first manifest written would make every later
    draw in the same run look dirty. Any other change counts, untracked files
    included.
- **On Kaggle, real runs should always be clean.** The notebook clones the
  repository at a commit and runs it unmodified, so `git_dirty` is `false`
  unless the notebook edits code. Notebooks stay thin runners with no logic
  (CLAUDE.md §7), so if a real run reports a dirty tree, something is wrong:
  stop and investigate. Do not rerun it as exploratory.
- **Only manifests.** *(Amended by ADR-015: clean sweep outputs and sanity
  reports are committed too.)* The whitelist covers `results/manifests/` and nothing
  else. Features, scorers, metrics files and figures stay ignored; this decision
  does not make `results/` a place to commit outputs.

**Alternatives considered.** *Label dirty runs but refuse only at report time*:
a long GPU run would be spent before the problem surfaced. *Accept dirty runs
if the diff is recorded*: a diff is not something a reader can check out and
rerun, and it invites "it was only a comment". *Keep manifests out of git and attach them to
notebook outputs*: those outputs are not durable and not reviewable in a pull
request. *Commit all of `results/`*: this would sweep in feature caches and
fitted scorers, which are large and fully regenerable.

---

## ADR-011 — How a seed becomes a support set

**Status: Decided by Ali Ekram, 2026-12-22** (proposed by Claude, all three
parts approved as written: the entropy mixes in dataset and category but not
strategy or `k`; supports are nested across `k`; the permutation is built from
the raw PCG64 bitstream). **Amended 2026-12-23** (approved by Ali Ekram): one
exception for sanity checks, at the end of this entry. Implemented in
[`fsad.data.sampling`](../src/fsad/data/sampling.py).

**Context.** [research_plan.md §2.6](research_plan.md) fixes the seeds
(`1000 … 1029`) and requires *common random numbers*: "the same candidate pool
ordering feeds every strategy at a given seed". It does not say how a seed
becomes an ordering. That mapping decides which images every reported support
set contains, so it is recorded here rather than left implicit in code.

**Decision.**

1. **Pool.** The category's `train/good` images, sorted by relative path, so
   the result does not depend on the order a filesystem lists files in.
2. **Candidate order.** A permutation of the pool from
   `SeedSequence([seed, h(dataset), h(category), h("order")])`, where `h` is the
   first 8 bytes of SHA-256, big-endian. It is computed as the stable argsort of
   `PCG64(...).random_raw(n)`.
3. **Shared across strategies, not across categories.** The dataset and
   category are mixed into the entropy and the strategy is not, so every
   strategy at a given seed sees the same order (CRN), while seed 1000 for
   *bottle* is unrelated to seed 1000 for *cable*.
4. **`k` is not mixed in.** The random strategy takes the first `k` candidates,
   so at one seed the 1-shot support is contained in the 2-shot support, which is
   contained in the 4-shot support, and so on. Comparisons across `k` become
   paired too.
5. **Strategy randomness** (k-means++ initialisation, coreset start point) comes
   from a separate stream, `h("strategy")`, so a strategy that consumes random
   numbers cannot change the order the others see.

**Why each part.**

- *Raw bitstream, not `Generator.permutation`.* NumPy's stability policy
  (NEP 19) guarantees the PCG64 bitstream and `SeedSequence`, but explicitly
  not the algorithms behind `Generator` methods, which may change between
  releases. An upgrade that changed `permutation` would silently change every
  support set. Sorting raw 64-bit draws depends only on the guaranteed part. A
  golden test (`test_golden_candidate_order`) pins the output.
- *SHA-256, not `hash()`.* Python salts `hash()` per process, so seeds would
  not reproduce between sessions.
- *Category in the entropy.* Without it, the same seed would pick the same
  *positions* in every category's sorted pool. Draws would then be correlated
  across categories. The analysis assumes they are not: plan §4.1 models draws
  as a `(1 | category:draw)` random effect nested in category, and §4.2's
  bootstrap resamples categories as independent units.
- *Nesting across k.* It costs nothing, and it makes "does adding shots help?"
  a within-draw question instead of a between-draw one.

**Commits us to.** Every manifest records the scheme (`seed_scheme`) and the
NumPy version. A manifest that already exists for a
`(dataset, category, k, strategy, seed)` must agree with a redraw. If it does
not (`ManifestConflictError`), the cause is investigated and the old manifest is
never silently overwritten. Changing this scheme after any result is reported
invalidates the comparison with earlier draws and requires a new ADR.

**Alternatives considered.** *One global RNG per run*: the order would depend on
which categories ran first. *Independent draws per `k`*: also valid, but it
throws away the pairing across `k` for no benefit. *Seed-only entropy*: rejected
for the cross-category correlation described above.

### Amendment, 2026-12-23: AnomalyDINO's slice selection, for sanity checks only

**Decision.** One support strategy does not follow the scheme above:
`anomalydino_slice` (`AnomalyDINOSliceStrategy`). It is allowed **only** in
runs whose config has `purpose: sanity_check`.

- **What it does.** It takes the category's `train/good` file names, sorted with
  Python's `sorted()`, and returns the slice `[seed*k:(seed+1)*k]`, where `seed`
  is AnomalyDINO's run index (0, 1, 2). This is
  `list_images(folder)[seed*k:(seed+1)*k]` at AnomalyDINO dd35b0f
  (`src/detection.py:76`, with `list_images` at `src/utils.py:30-32`). The paper
  states the same in section 4, footnote 4 (arXiv 2405.14529v3): the three runs
  use "the first k, second k and third k train samples".
- **What it does not use.** It ignores the seeded candidate order, so it is
  neither random nor nested across `k`.
- **Two deliberate differences from their code.**
  - A slice that runs past the end of the pool is refused. AnomalyDINO warns
    and continues with fewer than k images (`src/detection.py:80-81`), which is
    no longer a k-shot run.
  - Repeated file names in a pool are refused.

**Why the exception.** The sanity check exists to compare our implementation
with AnomalyDINO's published MVTec AD table. With our seeded draws, a gap
between our numbers and theirs could come from the code or from the choice of
support images. With their exact images, it can only come from the code (and
the differences listed in ADR-014). The fixed slices make poor experimental
draws, for the reasons the main decision gives: they are the same positions in
every category, and they do not sample the pool. So they are kept out of
everything else.

**How it is kept out of experiments.**

- **The strategy refuses.** Its constructor refuses every purpose but
  `sanity_check`. The pipeline builds it from the config before anything is
  read or written, so an experiment config that asks for it stops before any
  manifest, feature or result exists. A test covers every shipped
  non-sanity config.
- **Aggregation refuses.** `aggregate_results` / `summarise_results` refuse
  records of different purposes unless the caller passes
  `allow_mixed_purposes=True`, and the result is then labelled `"mixed"`.
  They never let `sanity_check` or `precision_check` records into an aggregate
  with `experiment` records, even with that flag.
- **Records say where they came from.** Manifests record
  `strategy: anomalydino_slice` and a `seed_scheme` naming the slice, and they
  live under their own file names (`k{K}_anomalydino_slice_seed{S}.json`). No
  record can be mistaken for a random draw.

**Commits us to.** The seeds 1000–1029 and the scheme above remain the only
source of supports for experiments, baselines and precision checks. A new
exception requires a new amendment.

---

## ADR-010 — Pixel metrics are computed at native ground-truth resolution

**Status: Decided by Ali Ekram, 2026-12-22** (proposed by Claude, approved with
the amendment in *Primary and secondary settings* below, after the official
implementations were checked).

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

3. **AnomalyDINO's own code already does this.** See *What the official code
   does* below. The method this project builds on evaluates at native
   resolution, so `native` is continuity with it, not a departure. PatchCore's
   code does something else, and that convention is available as a secondary
   setting rather than adopted as the default.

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

### What the official code does

The papers do not state their evaluation resolution — **neither PatchCore nor
AnomalyDINO states it in the text**, and both describe only bilinear upsampling
with Gaussian smoothing at sigma = 4 (PatchCore §3.3, AnomalyDINO §3.1).
PatchCore's "to match the original input resolution" is ambiguous between the
network input and the dataset image. The repositories settle it. Both were read
at the `main` branch on 2026-12-22.

**AnomalyDINO — [`dammsi/AnomalyDINO`](https://github.com/dammsi/AnomalyDINO) —
evaluates at native original resolution.**

| What | Where |
|---|---|
| Test image read at original resolution, `cv2.imread`, no resize | `src/detection.py:150` |
| The 448/672 resize happens **only** inside `prepare_image`, on the network tensor, and does not touch the loaded image | `src/backbones.py:106-109` (`Resize(smaller_edge_size, BICUBIC, antialias=True)`) |
| Anomaly map upsampled to `image_test.shape`, i.e. the original image; the comment calls these "full resolution" tiffs | `src/detection.py:190,193` |
| `dists2map`: `cv2.resize(..., INTER_LINEAR)` then `gaussian_filter(sigma=4)` | `src/utils.py:53-58` |
| Ground-truth mask loaded **unresized** | `src/post_eval.py:334` (`np.asarray(Image.open(gt_name))`) |
| Masks binarised as any non-zero | `src/post_eval.py:351` (`(ground_truth > 0)`) |
| Anomaly-free images get a zero map at prediction shape | `src/post_eval.py:336` |
| PRO: a vendored copy of MVTec's official `compute_pro`, 8-connectivity | `src/post_eval.py:182-310` |
| AUPRO integration limit 0.3 | `src/post_eval.py:317,451`; `run_anomalydino.py:181` |

So the primary comparison for this project needs no special setting: AnomalyDINO
already scores the way ADR-010 specifies.

**PatchCore — [`amazon-science/patchcore-inspection`](https://github.com/amazon-science/patchcore-inspection) —
evaluates at 224x224, and resizes the masks.**

| What | Where |
|---|---|
| Defaults `resize=256`, `imagesize=224` | `src/patchcore/datasets/mvtec.py:45-46` |
| **The mask gets the same geometric transform as the image**: `Resize(256)` then `CenterCrop(224)` then `ToTensor()` | `src/patchcore/datasets/mvtec.py:74-80` (image), `82-87` (mask) |
| `transforms.Resize` defaults to **bilinear**, so mask boundaries become fractional | torchvision default, applied at `mvtec.py:83` |
| Masks then passed as `ground_truth_masks.astype(int)` — truncation toward zero, on values `ToTensor` put in `[0, 1]`, so **only pixels interpolating to exactly 1.0 count as anomalous** | `src/patchcore/metrics.py:48,51` |
| Anomaly map upsampled to the **network input**, not the dataset image: `RescaleSegmentor(target_size=input_shape[-2:])` = 224x224 | `src/patchcore/patchcore.py:73-74` |
| Bilinear, `align_corners=False`, then Gaussian sigma=4 | `src/patchcore/common.py:190,199-201` |
| Two different pixel AUROCs are reported: over **all** test images and over **only anomalous** ones | `bin/run_patchcore.py:181-196` (`full_pixel_auroc`, `anomaly_pixel_auroc`) |

Two consequences bound what any comparison against PatchCore's pixel numbers can
mean, both measured here rather than assumed:

1. **The centre crop discards the image border.** A 256-resize into a 224 centre
   crop drops 16 pixels on each edge, about 12.5% of each axis. On a 1024x1024
   MVTec category that is the outer 64 original pixels: a defect lying there is
   removed from the evaluation outright. Verified in
   `test_patchcore_convention_discards_the_image_border`.
2. **Thin regions disappear; solid ones mostly survive.** The mask is reduced to
   the 256 grid before cropping, so a defect thinner than the reduction factor
   vanishes: a 2x60 line in a 1024x1024 mask leaves **zero** surviving pixels,
   and a 5x5 blob in a 900x900 mask leaves one. Solid blocks, by contrast, keep
   roughly their area scaled by `(256 / side)^2` — measured ratios 0.95 to 1.01
   across the 700, 840, 900, 1000 and 1024 side lengths MVTec actually uses. So
   this is not a uniform erosion of every boundary, which an earlier draft of
   this entry wrongly claimed; it is the loss of *small and thin* regions
   specifically. That is the worse failure for AUPRO, which weights every region
   equally, so a vanished thin scratch leaves the denominator entirely.

**PRO is not implemented in PatchCore's repository at all.** The comments at
`bin/run_patchcore.py:181` and `:187` read "Compute PRO score & PW Auroc", but
both call `compute_pixelwise_retrieval_metrics`, which returns AUROC, FPR, TPR
and an F1-optimal threshold and nothing else (`src/patchcore/metrics.py:28-76`).
There is no PRO or AUPRO code in the repository. **PatchCore's published PRO
numbers therefore cannot be reproduced from its public code**, and this project
should not present any AUPRO comparison against PatchCore as like-for-like.

### Primary and secondary settings (author's amendment, 2026-12-22)

- **`native` is the primary setting for all of this project's results.** Every
  reported pixel AUROC and AUPRO uses it.
- **A secondary "literature convention" setting may be computed only for
  baseline sanity checks against published numbers, and must always be labelled
  as such.** It is implemented as `eval.pixel_metric_resolution:
  patchcore_224`, reproducing PatchCore's geometry — resize 256, centre-crop
  224, masks included, with the `>= 1` truncation — in
  `fsad.eval.resolution`. Using it emits a warning naming it a
  literature-convention run, so the label reaches the log rather than depending
  on someone remembering.
- No equivalent setting is needed for AnomalyDINO: its convention **is**
  `native`.
- A bare integer resolution remains available as a sensitivity-check escape
  hatch, also never a headline number.

**Commits us to.**

- Stating the evaluation resolution in **every** table that reports pixel AUROC
  or AUPRO, since neither paper states its own.
- Labelling any `patchcore_224` or integer run as a sanity check in the same
  table cell, never silently mixing it with primary results.
- Not presenting any AUPRO comparison against PatchCore as like-for-like, since
  its repository contains no PRO implementation.
- Recording, when comparing pixel AUROC against PatchCore, **which** of its two
  pixel AUROCs is being quoted.
- These join the comparability caveats already in
  [research_plan.md §3.3](research_plan.md#33-comparability-caveats-carried-from-the-literature-review).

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
