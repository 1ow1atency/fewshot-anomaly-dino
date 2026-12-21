# Notebooks

Thin runner notebooks for Kaggle and Google Colab only. They clone the repo,
`pip install -e .`, set `DATA_ROOT`, and call the CLI entry points in
[scripts/](../scripts/).

No logic lives here. Anything worth keeping belongs in `src/fsad/` where it can
be tested and reviewed.
