# Few-Shot Industrial Anomaly Detection using DINOv2 with Cross-Domain Generalization

**Work in progress.** Project scaffolding only — no model, dataset, or training
code yet, and no results.

No experimental numbers appear in this README until they come from a results
file produced by a script in [scripts/](scripts/), traceable to a config, a
random seed, and a git commit hash. See [CLAUDE.md](CLAUDE.md) for the project
rules this repository is held to.

## Layout

```
src/fsad/        library code (data, features, models, eval, utils)
configs/         YAML experiment configs — the source of truth for a run
scripts/         CLI entry points: extract, fit, evaluate
notebooks/       thin Kaggle/Colab runners, no logic
tests/           CPU smoke tests
app/api/         FastAPI inference service
app/ui/          Streamlit demo UI
docker/          container recipes
docs/            report sources and diagrams
results/         experiment outputs (gitignored)
```

## Background

[docs/literature_review.md](docs/literature_review.md) surveys few-shot and
zero-shot industrial anomaly detection, states what AnomalyDINO already
establishes, and proposes candidate research gaps. Every paper there is verified
against arXiv, a venue page, or the official repository; anything unverified is
quarantined in its own section. Numbers quoted from papers are kept in a clearly
labelled table and are **not** results of this project.

[docs/research_plan_summary.md](docs/research_plan_summary.md) is a one-page
plain-language summary written for readers and recruiters.
[docs/research_plan.md](docs/research_plan.md) is the full experiment plan —
approved by the project author. It states which splits may be used for
what, and why MVTec AD can only be a development set while VisA is the single
frozen transfer test.

[docs/datasets.md](docs/datasets.md) surveys MVTec AD and VisA in full, with
MVTec LOCO AD and MVTec AD 2 covered briefly as stretch goals. Every category
name, image count, folder layout and licence there is verified against an
official page, paper, evaluation script or download header, and each is marked
with where it came from; what could not be verified is listed as TBD rather than
filled in. It also records what the datasets' licences permit this public
repository to show, which differs between MVTec (CC BY-NC-SA 4.0) and VisA
(CC BY 4.0).

[docs/decisions.md](docs/decisions.md) is the decision log: what was decided,
what forced it, and what it commits the project to.

## Setup

Primary platform is the Kaggle notebook image (**Python 3.13**); Google Colab
is also Python 3.13. Local development uses the same version.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -e .
pytest                       # CPU smoke test
```

[constraints-kaggle.txt](constraints-kaggle.txt) records what the Kaggle GPU
image actually ships. It is a reference, not something to install from. To make
a local pass real evidence that the code runs on Kaggle, align `torch` with it:

```bash
pip install torch==2.11.0 torchvision==0.26.0 numpy==2.1.3 scipy==1.16.3 \
            scikit-learn==1.6.1
```

The demo app stack is separate, so experiment runs do not install a web stack
they never use:

```bash
pip install -r requirements-app.txt
```

## Data

Datasets are never committed. Point `DATA_ROOT` at your local dataset
directory:

```bash
export DATA_ROOT=/path/to/datasets
```

## License

[MIT](LICENSE)
