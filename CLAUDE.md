# CLAUDE.md — project rules

Project: **Few-Shot Industrial Anomaly Detection using DINOv2 with Cross-Domain
Generalization.**

These rules apply to every session in this repository, without exception and
without needing to be restated. When a request conflicts with a rule below,
stop and say so rather than quietly working around it.

## 1. Honesty of results

- **NEVER fabricate or estimate experimental results.** Not as a placeholder,
  not as an illustration, not "for now".
- Every number that appears in the README, the report, the docs, a figure, a
  table, a commit message, or a chat summary must come from a results file that
  a script in [scripts/](scripts/) actually produced.
- Each results file must record, next to its numbers: the config that produced
  it, the random seed, and the git commit hash of the working tree at run time.
  A number without that provenance does not get written down.
- **A dirty working tree never backs a reported result.** A commit hash from a
  tree with uncommitted changes does not identify the code that ran. Manifests
  and results files with `git_dirty: true` may never back a reported number,
  and neither may `git_dirty: null`: if cleanliness cannot be checked, it counts
  as dirty. Dirty-tree runs are allowed only for exploratory or debug work,
  must be labelled `exploratory: true` in the file they write, and never reach
  the README, the report or a figure. Writers get their provenance from
  [`fsad.utils.provenance.run_provenance`](src/fsad/utils/provenance.py), which
  refuses a dirty tree unless the run is declared exploratory. Reported
  aggregates go through
  [`fsad.eval.aggregate.aggregate_results`](src/fsad/eval/aggregate.py) /
  `summarise_results`, which refuse such inputs unless `exploratory=True` is
  passed, and then label the output exploratory. On Kaggle the repository is
  cloned at a commit, so real runs should always be clean. A dirty real run is
  a fault to investigate, not something to rerun as exploratory. Reasoning:
  ADR-012 in [docs/decisions.md](docs/decisions.md).
- If a number is not yet measured, write `TBD` — never a guess, and never a
  figure copied from a paper and presented as ours.
- **Undefined metric values are never averaged away.** Metrics return `nan` when
  a quantity is undefined, so one degenerate cell cannot abort a long sweep.
  Every aggregate of a headline metric therefore goes through
  [`fsad.eval.aggregate`](src/fsad/eval/aggregate.py), which **counts the `nan`
  values and raises** unless the caller passes `allow_nan=True`. When it is
  passed, the `nan` count is written into the results file next to the number
  and must be reported alongside it. "Mean over 30 draws" and "mean over the 27
  draws that produced a value" are different numbers; reporting the second as
  the first is the kind of quiet error rule 1 exists to prevent. Never reach for
  `numpy.nanmean`, which drops them silently, or plain `numpy.mean`, which
  poisons the whole result.

## 2. Experimental hygiene

- **Test sets are never used for fitting**, feature adaptation, threshold
  selection, or hyperparameter tuning. Test data is for measurement only, once.
- **Few-shot support images are sampled only from the train/good split.** The
  seed and the chosen file names are written to disk with the run, so the exact
  support set can be reproduced and audited.
- Any tuning happens on a validation split carved out of train, or on a
  different dataset than the one being reported.
- Cross-domain claims must state plainly which dataset was fitted on and which
  was evaluated on.

## 3. Reproducibility

- All experiments are **config-driven**: a YAML file in [configs/](configs/) is
  the single source of truth for a run. No hidden defaults scattered in code,
  no numbers passed only on the command line.
- All experiments are **deterministically seeded** via
  `fsad.utils.seed.set_seed`.
- Re-running the same config at the same commit must reproduce the same
  numbers.

## 4. Compute budget

- Code must pass a **CPU smoke test** on a tiny subset (a few images), so the
  pipeline can be verified without a GPU.
- Real experiments must run on a **single 16 GB GPU** (Kaggle/Colab T4).
- Avoid large backbones and full-resolution memory banks unless the cost is
  justified and the justification is written down. Prefer coreset subsampling,
  feature downsampling, and smaller ViT variants.
- Primary platform is the Kaggle notebook image (Python 3.13); code must also
  run on Google Colab. Do not depend on anything available on only one of them.
- **Local dev must use APIs available in the versions in
  [constraints-kaggle.txt](constraints-kaggle.txt); these are re-verified in the
  first Kaggle notebook run.** The local `.venv` deliberately holds Kaggle's
  `torch` (2.11.0), `numpy` (2.1.3), `scipy` (1.16.3) and
  `scikit-learn` (1.6.1) rather than the newest releases, so a local pass is
  real evidence the code runs on Kaggle. All five are measured values, not
  guesses.

## 5. Data and secrets

- **Datasets are never committed.** The dataset location comes from the
  `DATA_ROOT` environment variable; there is no hardcoded path and no fallback
  that writes into the repo.
- **Never read, print, echo, log, or write API keys, tokens, or the contents of
  `kaggle.json`.** Do not open those files to "check" them. If a credential is
  needed, say which environment variable is missing and stop.
- Never commit anything matched by the secrets section of
  [.gitignore](.gitignore), and never weaken those rules.

## 6. Git

- **Never add `Co-Authored-By` trailers, AI attribution lines, "Generated with"
  footers, or tool signatures** to commit messages or pull request
  descriptions. This is enforced by [`attribution`](.claude/settings.json), set
  to empty `commit`/`pr` strings with `sessionUrl: false`, and must also be
  respected when writing messages by hand. (`attribution` superseded
  `includeCoAuthoredBy` in Claude Code v2.0.62; the deprecated key is kept
  alongside it for clients older than that. The bare `attribution: false` form
  is deliberately avoided: it needs v2.1.281+, and older clients reject the
  whole settings file.)
- **Never change `git user.name` or `git user.email`**, globally or locally.
- Do not create remotes, push, or force-push without being asked.

### Phase workflow

Every phase of work follows this cycle. It applies from 2026-12-22 onward.

1. **Open an issue** with `gh issue create`, describing the task and its
   acceptance criteria before any code is written.
2. **Work on a branch** named for the work (`feat/metrics`, `fix/...`), with
   **small commits** that each stand on their own.
3. **Push the branch** and **open a pull request** with `gh pr create`. The body
   must say `Closes #<issue>`, and describe what was done, how it was tested,
   and **any judgment calls** made along the way.
4. **Never merge.** The author reviews and merges every pull request himself.
   Do not merge, squash-merge, rebase-merge, or enable auto-merge, and do not
   push to `main` once a branch is open for that work.

Documentation-only changes that the author asks for directly may still go
straight to `main`; anything touching `src/`, `tests/`, `configs/` or `scripts/`
goes through the cycle above.

## 7. Working style

- **Nearest-neighbour search is implemented in PyTorch, not faiss.** `faiss-cpu`
  was removed after it was found to abort the interpreter on macOS when used
  alongside `torch` (duplicate OpenMP runtimes). Any implementation must be
  exact, must chunk both queries and the memory bank to bound peak memory, and
  must be tested against `sklearn.neighbors.NearestNeighbors` for identical
  results. Reasoning and the full obligation list:
  [docs/decisions.md](docs/decisions.md).
- **Record decisions that shape the project** in
  [docs/decisions.md](docs/decisions.md): what was decided, what forced it, and
  what it commits us to.
- **Ask before adding any new heavy dependency** (anything that pulls a large
  binary wheel, a second deep-learning framework, or a service) **or changing
  the architecture.** Propose it, wait for an answer.
- Prefer **small, reviewable changes**, each with a short summary of what
  changed and why.
- Code goes in `src/fsad/` where it can be tested. Notebooks stay thin runners
  with no logic.
