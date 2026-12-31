# Running experiments on Kaggle

How a sweep gets from a commit in this repository to committed results. The
notebooks in [notebooks/](../notebooks/) are thin runners: every step they take
is a script in [scripts/](../scripts/). Each notebook begins with its own
click-by-click steps; this page covers the whole loop around them.

The rules behind it are in [CLAUDE.md](../CLAUDE.md) §1 and §3, ADR-012 and
ADR-015 ([decisions.md](decisions.md)):

- results come from a clean tree at a tagged commit;
- every results file names its config, seed and commit;
- a sweep directory holds one sweep run at one commit.

## 0. One-off: the dataset

1. **Accept MVTec's licence** on
   <https://www.mvtec.com/company/research/datasets/mvtec-ad>. MVTec AD is
   CC BY-NC-SA 4.0. Do this before anything is downloaded.
2. **Phone-verify your Kaggle account.** Kaggle allows Internet in notebooks only
   after phone verification. Both notebooks need it: one downloads the data, the
   other clones this repository and downloads the DINOv2 weights.
3. Tag a commit (section 1) and run
   [kaggle_01_fetch_mvtec.ipynb](../notebooks/kaggle_01_fetch_mvtec.ipynb) with no
   accelerator. Follow the steps in its first cell. It checks:
   - the server's ETag and size against [datasets.md](datasets.md) §1.6;
   - the archive's MD5;
   - every count and image header with `scripts/check_datasets.py`, on a copy
     extracted in `/tmp`.
4. Only after all three pass is the archive moved into the output, where it is
   checked again by size and MD5. The output is the **official archive, one
   file**, plus four JSON reports. The extracted tree is never saved: Kaggle keeps
   at most 500 output files (section 5, ADR-016).
5. From that version's **Output**, create a **private** Kaggle dataset. Before
   creating it, check the dialog shows 5 files and about 5.27 GB. Never make it
   public: the licence is non-commercial share-alike, and this project does not
   redistribute the data (datasets.md §5).

Do this once. Every sweep afterwards attaches the same private dataset, and
notebook 02 extracts it again in each session (section 2).

## 1. Tag the commit to run

A run uses a **tag**, never a branch. A branch moves; a tag names one commit, and
`scripts/kaggle_env.py check-clone` refuses anything that is not a clean,
detached checkout of exactly that tag.

```bash
git checkout main && git pull
git status                     # must be clean
git tag -a run-2026-12-23-precision -m "precision_check sweep"
git push origin run-2026-12-23-precision
```

Name tags `run-<date>-<what>` for sweeps and `data-fetch-<date>` for the dataset
fetch. Push only the tag you are about to run. A tag is not moved or reused once
results exist for it: if the code needs a fix, make a new tag and start a new
sweep (ADR-015).

## 2. Run a sweep

Open [kaggle_02_run_sweep.ipynb](../notebooks/kaggle_02_run_sweep.ipynb) on Kaggle
and follow the steps in its first cell:

- **Accelerator:** GPU T4. **Internet:** on.
- **Input:** attach the private MVTec dataset.
- **Parameters:** `GIT_TAG` and `SWEEP`. `DATASET_DIR` (default `/kaggle/input`)
  and `DATA_ROOT` (default `/tmp/mvtec_data`, scratch) rarely need changing.

What it does, in order:

1. Clones the tag into **`/tmp`**, checks the clone, and installs what is
   missing. The clone is not part of the saved output. It does not touch
   Kaggle's torch, torchvision, numpy, scipy or scikit-learn. If one of those
   does not satisfy [requirements.txt](../requirements.txt), it stops.
2. Runs **one session**, `scripts/kaggle_env.py session`
   ([`fsad.utils.session`](../src/fsad/utils/session.py)). These are the steps
   the notebook used to run cell by cell, each the same script call:
   1. **Environment record**, into `results/sweeps/<name>/environment/`: the
      package versions (pillow included), torch's CUDA build, and the GPU.
   2. **Data staging**, with `scripts/stage_mvtec.py prepare`:
      - finds `mvtec_anomaly_detection.tar.xz` under `DATASET_DIR`;
      - checks its size and MD5 against [datasets.md](datasets.md) §1.6;
      - reads it to the end, to measure what it unpacks to and to catch a
        truncated archive;
      - checks there is room for that plus 512 MiB on `DATA_ROOT`'s disk;
      - extracts it there and runs the full integrity check, every count and
        every image header.

      If Kaggle has unpacked the archive in the dataset, the extracted tree is
      linked instead and gets the same full check. It cannot be checked by MD5,
      and the report says so. The report is saved as
      `results/sweeps/<name>/environment/data-staging_<utc>.json`, even on
      failure.
   3. **Dataset check** (`check_datasets.py`), with `DATA_ROOT` set.
   4. **Feature cache:** points `results/features` at `/tmp`. The cache is
      large and never saved.
   5. **Restore** of an earlier session's outputs, if `RESUME_FROM` is set
      (section 3).
   6. **Dry run:** validates every run and checks the disk estimate against
      `disk.max_cache_gb` and free space.
   7. **The sweep.**

   The first failing step stops the session, and the cell fails with that step's
   exit code.
3. **Saves one file: `/kaggle/working/<sweep>_outputs.tar.gz`.** It holds
   `results/sweeps/<name>/` and `results/manifests/`. That covers:
   - `sweep.json`, the generated configs and the per-run results;
   - `progress.jsonl`;
   - the environment and data-staging records;
   - the support manifests.

   Its first member, `outputs_manifest.json`, lists every other file with its
   size and SHA-256. Each time the archive is written, it is read back and
   checked against that list before it replaces the previous one. It is
   written:
   - during the sweep, after each change to the progress log, at most once a
     minute;
   - at the end;
   - when a step fails or the session is interrupted.

   Kaggle keeps at most 500 output files (section 5), and this keeps the output
   at one file whatever the sweep's size.

To check an archive anywhere:
`python scripts/kaggle_env.py verify --archive <sweep>_outputs.tar.gz`.

**Notebook 02 as of PR #12** (clone in `/kaggle/working`, one cell per step)
still works with newer code, and `tests/test_notebooks.py` keeps its calls valid.
Use it only for `precision_check`: about 177 output files, under the limit. Its
output is the whole clone plus a `<sweep>_outputs.tar.gz` without a manifest.

**Order of sweeps:**

1. **`sweeps/precision_check.yaml` first.** It has 30 runs on one category. It
   settles the float16 question, and its progress log shows how long a run takes
   on a T4.
2. **`sweeps/sanity_anomalydino_672_dev.yaml`: sanity stage A.** It has 120 runs
   on the 8 DEV categories at 672. Bring the results back (section 4) and run
   `compare_sanity.py` on it. A FAIL means investigation, never tuning, on DEV
   only ([sanity_check.md](sanity_check.md)). There are two ways forward:
   - **If one registered deviation is suspected** (OpenCV decoding, or
     randomized PCA), write a controlled-experiment sweep in `sweeps/experiments/`.
     It runs on DEV only, with that one override, at the same code. Run it like any
     sweep, list the claim in `sweeps/explanations/sanity_anomalydino_672_dev.yaml`,
     and rerun `compare_sanity.py` with `--explanations`. If every non-passing
     value is explained, the verdict is PASS WITH EXPLAINED DEVIATIONS, which
     unlocks stage B.
   - **Otherwise it is a bug.** Fix it, tag, and run stage A again under a new
     sweep name.
3. **`sweeps/sanity_anomalydino_448.yaml`: sanity stage B**, once. It scores
   the HELD-OUT test sets, which the research plan allows once here, with
   AnomalyDINO's fixed configuration (§2.3).
   - It needs stage A's verdict, `results/reports/sanity_anomalydino_672_dev.json`,
     committed with outcome PASS.
   - Tag a commit after that verdict is merged.
   - `run_sweep.py` refuses to start, even the dry run, unless the verdict is a
     PASS and the code at the tag is the code that passed. Code here means `src/`,
     `scripts/`, `configs/`, `pyproject.toml` and `requirements.txt`; docs and
     results may differ.

**The first run also re-verifies [constraints-kaggle.txt](../constraints-kaggle.txt)**
(CLAUDE.md §4). Compare the environment record with it. If a version differs,
update the constraints file and the local `.venv` in a separate PR.

## 3. If a session stops early

A Kaggle session ends at its time limit. The sweep resumes from the last finished
run:

1. Start a new version of notebook 02 with the **same** `GIT_TAG` and `SWEEP`.
2. **Add Input → Notebook Output**, and pick the previous version.
3. Set `RESUME_FROM` to the previous version's archive:
   `/kaggle/input/<notebook-slug>/<sweep>_outputs.tar.gz`. The folder holding it
   works too, if it holds only one such archive.

The restore step first checks the archive against its manifest. A truncated or
altered archive is refused before anything is copied. It then copies the earlier
results back. It never overwrites a file, and it stops if a file differs. The new
session's archive holds the earlier results as well as its own, so the latest
archive is always the complete one.

`restore --from` also accepts two other sources:

- **The archive unpacked by Kaggle** (whether Kaggle unpacks a `.tar.gz` in a
  Notebook Output input is not verified). This is a folder with
  `outputs_manifest.json` and `results/`, and it is checked against the same
  manifest.
- **The output of notebook 02 as of PR #12:** the saved clone's
  `fewshot-anomaly-dino` folder. It has no manifest, so it is restored as
  before, unverified, with a warning.

The sweep then does three things:

- it skips every run whose results file passes all its checks: same commit, same
  sweep definition, same config hash, same seed, and a metric present;
- it runs the rest;
- it refuses outright if the tag, the sweep file or the exploratory flag changed.

**Not verified yet:** whether Kaggle keeps the output of a version that was
stopped by the time limit. The archive is rewritten, verified, after each change
to the progress log, at most once a minute. If Kaggle keeps the output at all,
the archive is the last complete one. That loses at most the runs of the last
minute or so, which the resumed sweep runs again. A kill in the middle of a
write leaves the previous archive plus a stray `.part` file, which restore
ignores. Check this on the first long run. If
Kaggle keeps nothing, split the sweep before it reaches the limit: run it as
several sweep files with fewer categories each. A sanity sweep cannot simply be
split: each stage of the criterion names exactly one sweep. Splitting one is a
criterion change, made and approved before the run.

**Measured in the precision check** (2026-12-31, tag `run-precision-2027-01-01`,
GPU T4 x2; [results/reports/precision_check.md](../results/reports/precision_check.md)):

- **Runtime per run:** the 28 runs that did not build a feature cache took
  63.0–67.9 s each (median 64.3 s) on screw, at 448, with pixel metrics and
  latency profiling. The two runs that built a cache took 156.9 s (float32) and
  145.0 s (float16), of which feature extraction took 87.0 s and 81.0 s.
- **Whole sweep:** `sweep_start` to `sweep_end` took 2121.0 s for 30 runs. The
  Kaggle version took 2273.7 s in all, by Kaggle's own count.
- **Free space on `/tmp`:** 2683662770176 bytes, as data staging measured it
  before extraction.

**Still not measured:** the size of `/kaggle/working`.

## 4. Bring the results back

1. Download `<sweep>_outputs.tar.gz` from the version's **Output** tab.
2. Restore it straight from the download. It is checked against its manifest
   first, then copied with the same never-overwrite check the notebook uses:

   ```bash
   git checkout main && git pull
   git checkout -b results/precision-check-2027-01-02
   .venv/bin/python scripts/kaggle_env.py restore --from ~/Downloads/precision_check_outputs.tar.gz
   git status    # only new files under results/sweeps/<name>/ and results/manifests/
   ```

   If the archive came from notebook 02 as of PR #12, it has no manifest, and
   `restore` refuses it with a hint. Unpack it into a scratch directory instead
   (**not** into the repository), and restore from that:
   `mkdir -p /tmp/kaggle_out && tar xzf <archive> -C /tmp/kaggle_out`, then
   `restore --from /tmp/kaggle_out`.

3. Check the progress log (`results/sweeps/<name>/progress.jsonl`). It should end
   in `sweep_end`, with no `run_failed`. The `git_commit` in `sweep.json` should be
   the tag's commit.
4. For a sanity sweep, write the comparison report and verdict:

   ```bash
   .venv/bin/python scripts/compare_sanity.py --sweep sweeps/sanity_anomalydino_672_dev.yaml   # stage A
   .venv/bin/python scripts/compare_sanity.py --sweep sweeps/sanity_anomalydino_448.yaml       # stage B
   ```

   The script reads the criterion from `docs/sanity_check.md` and picks the
   stage by sweep name. It writes `results/reports/<sweep>.md` and
   `results/reports/<sweep>.json`; stage B's sweep requires the second file. The
   report states whether the criterion at the results' commit is identical to
   the one used. For stage B, it also states whether stage A's verdict is a PASS
   for the same code.
5. Commit the results and the report on the branch, push, and open a PR. The PR
   body names the tag, the sweep and the Kaggle notebook version.

Only clean, non-exploratory output is committed. `-exploratory` directories and
reports are git-ignored (ADR-015).

**Never commit `kaggle.json` or any token.** If you use the Kaggle CLI to download
outputs instead of the browser, your credentials stay where the Kaggle CLI expects
them, outside this repository.

## 5. Troubleshooting

### The MVTec fetch fails with HTTP 403 (fixed, issue #9)

**What happened.** On 2026-12-27 notebook 01 stopped at the HEAD request with
HTTP 403 Forbidden. A diagnostic run on Kaggle the same day showed:

- `curl` HEAD returned 200, with both curl's default User-Agent and
  `Mozilla/5.0`;
- Python's `urllib`, sending its default `Python-urllib/3.13`, got 403.

The server reported the expected size (5264982680) and ETag
(`eefca59f2cede9c3fc5b6befbfec275e`). MVTec's server refuses Python's default
User-Agent; the archive itself had not changed. The 403 reproduced locally.

**The fix.** `fsad.data.fetch` now sends its own, honest User-Agent on every
request, HEAD and GET:

```
fewshot-anomaly-dino-fetch/<version> (+https://github.com/1ow1atency/fewshot-anomaly-dino)
```

It is the module constant `USER_AGENT`. It is never a browser string. A HEAD
with it returned 200 with the recorded size and ETag (2026-12-27).

To check it again from a machine with network:

```bash
FSAD_NETWORK_TESTS=1 .venv/bin/python -m pytest tests/test_fetch.py -k official
```

That test sends one HEAD request and downloads nothing.

**If a fetch fails again**, the error names the HTTP status, the method, the
URL and the User-Agent that was sent:

- **403 with this User-Agent:** the server's policy has changed. Do not switch
  to a browser string. Record it here and ask MVTec, or download through their
  website.
- **A different ETag or size:** MVTec re-uploaded the archive. The fetch stops
  before downloading, so `docs/datasets.md` §1.6 can be checked first.

### The saved output is cut off at 500 files (fixed: dataset issue #11, sweeps issue #13)

**What happened.** On 2026-12-27, version 2 of notebook 01 (tag
`data-fetch-2026-12-27b`) ran without an error. Its `integrity_report.json`,
written inside the session, said `"ok": true`. But when a dataset was being created
from the version's output, Kaggle's dialog showed
`mvtec_data (218.95 MB, 500 files)`. Kaggle keeps **at
most 500 files** of a notebook's saved output and drops the rest without an
error. MVTec AD has over 5,000 images and masks. The output was incomplete, and no
dataset was created from it.

**The fix (ADR-016).** The dataset is carried as the official archive, one
file:

- **Notebook 01** downloads to `/tmp/mvtec_download` and keeps the archive
  (`fetch_mvtec.py --keep-archive`). It extracts to `/tmp/mvtec_scratch` and
  runs the full integrity check there. Only then does
  `stage_mvtec.py save-archive` move the archive into `/kaggle/working/mvtec_data`,
  where it is checked again. `save-archive` refuses unless the integrity report
  passed and covers all 15 categories. The output is five files: the archive and
  four JSON reports.
- **Notebook 02** stages the data from the archive in every session
  (section 2, step 3).

**Checks that would have caught it.** The check inside the session was not
enough, because the loss happens when Kaggle saves the output, after the session
ends. Two checks now cover it:

- the dataset dialog must show 5 files and about 5.27 GB;
- notebook 02 checks the archive's MD5, or every count of an extracted tree,
  every time it runs.

**Settled by the first run** (precision check, 2026-12-31; data-staging record
summarised in [results/reports/precision_check.md](../results/reports/precision_check.md)):

- **Kaggle did not unpack the `.tar.xz` in the dataset.** Staging found one
  archive and no extracted tree (`source: archive`). The archive's size and MD5
  check passed, and so did the full integrity check, image headers included.
- **The single 5.26 GB output file was accepted.** The dataset made from
  notebook 01's output held the archive, and its MD5 matched.
- **Staging took 90 s** (21:57:30 to 21:59:00 UTC; the record's timestamps have
  one-second resolution).

**Notebook 02's own output (fixed, issue #13).** Notebook 02 used to save its
whole clone, `/kaggle/working/fewshot-anomaly-dino`. Counted from the repository
and the sweep files on 2026-12-27:

| What | Files |
|---|---:|
| Tracked files in the clone | 117 |
| `precision_check` (30 runs, a config and a results file each) | 60 |
| `sanity_anomalydino_672_dev` (120 runs) | 240 |
| `sanity_anomalydino_448` (225 runs) | 450 |

Each total excludes support manifests, `.git` and the progress log. Stage B
would have passed 500 on configs, results and clone alone (at least 567). Stage A
would have come close (at least 357, before its manifests).

Now the clone lives in `/tmp`, and the session saves one verified
`<sweep>_outputs.tar.gz` (section 2). Resume and `restore` read from it
(section 3). The design is recorded in ADR-017.
