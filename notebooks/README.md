# Notebooks

Thin runner notebooks for Kaggle and Google Colab only. They clone the repo at a
git tag, install only what is missing, set `DATA_ROOT`, and call the entry points
in [scripts/](../scripts/).

| Notebook | What it runs |
|---|---|
| [kaggle_01_fetch_mvtec.ipynb](kaggle_01_fetch_mvtec.ipynb) | `scripts/fetch_mvtec.py`, `scripts/check_datasets.py` and `scripts/stage_mvtec.py save-archive`. It downloads MVTec AD, extracts and checks it in scratch, and saves only the verified archive (one file) as output for a private Kaggle dataset. Kaggle keeps at most 500 output files (ADR-016). |
| [kaggle_02_run_sweep.ipynb](kaggle_02_run_sweep.ipynb) | `scripts/kaggle_env.py session`, which runs `scripts/stage_mvtec.py prepare`, `scripts/check_datasets.py`, `restore` and `scripts/run_sweep.py` in turn. It clones into `/tmp`, verifies and extracts the attached archive, runs or resumes one sweep file, and saves one verified `<sweep>_outputs.tar.gz`: during the sweep, at the end and on failure (issue #13). |

The whole loop is in [docs/kaggle_workflow.md](../docs/kaggle_workflow.md): tag,
run, resume, and bring results back by pull request.

No logic lives here. Anything worth keeping belongs in `src/fsad/` where it can
be tested and reviewed. [tests/test_notebooks.py](../tests/test_notebooks.py)
holds the notebooks to parameters plus checked subprocess calls. It also checks
that every script and option they use exists.
