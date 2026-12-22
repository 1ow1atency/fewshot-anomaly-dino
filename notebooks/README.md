# Notebooks

Thin runner notebooks for Kaggle and Google Colab only. They clone the repo at a
git tag, install only what is missing, set `DATA_ROOT`, and call the entry points
in [scripts/](../scripts/).

| Notebook | What it runs |
|---|---|
| [kaggle_01_fetch_mvtec.ipynb](kaggle_01_fetch_mvtec.ipynb) | `scripts/fetch_mvtec.py` and `scripts/check_datasets.py`. It downloads MVTec AD, verifies it, and leaves it as output for a private Kaggle dataset. |
| [kaggle_02_run_sweep.ipynb](kaggle_02_run_sweep.ipynb) | `scripts/kaggle_env.py` and `scripts/run_sweep.py`. It runs, or resumes, one sweep file and saves results and manifests. |

The whole loop is in [docs/kaggle_workflow.md](../docs/kaggle_workflow.md): tag,
run, resume, and bring results back by pull request.

No logic lives here. Anything worth keeping belongs in `src/fsad/` where it can
be tested and reviewed. [tests/test_notebooks.py](../tests/test_notebooks.py)
holds the notebooks to parameters plus checked subprocess calls. It also checks
that every script and option they use exists.
