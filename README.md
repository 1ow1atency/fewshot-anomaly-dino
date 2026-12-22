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
sweeps/          sweep grids expanded into individual runs by scripts/run_sweep.py
results/         experiment outputs (gitignored except manifests, sweeps, reports)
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

[docs/sanity_check.md](docs/sanity_check.md) pre-registers the pass criterion for
reproducing AnomalyDINO's few-shot MVTec AD result. It was written before any run.
[docs/kaggle_workflow.md](docs/kaggle_workflow.md) covers the whole loop for a run:
tag a commit, run the Kaggle notebooks, resume, and bring results back by pull
request.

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

**The code in this repository is [MIT](LICENSE).** Datasets are not included and
are not covered by it.

Figures derived from a dataset carry **that dataset's licence, not the MIT
grant**, because a heatmap overlay or a cropped sample is adapted material:

| Derived from | Licence of the figure | Attribution |
|---|---|---|
| MVTec AD, MVTec LOCO AD, MVTec AD 2 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | MVTec Software GmbH, citing Bergmann et al. |
| VisA | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Zou, Jeong, Pemula, Zhang and Dabeer (Amazon Science) |

The MVTec row matters: CC BY-NC-SA is **non-commercial** and **share-alike**, so
those figures cannot be relicensed under MIT and the MIT grant does not reach
them. Rather than leave that ambiguous, this repository states it plainly —
the two licences sit side by side and neither overrides the other.

Two commitments follow, and are kept:

- **No dataset images are baked into the Docker image.** Data is mounted at run
  time via `DATA_ROOT`. Publishing an image containing MVTec images would be
  redistribution under non-commercial terms.
- **The demo app stays free and non-commercial.** It ships no dataset images and
  reads whatever `DATA_ROOT` points at.

Full licence analysis, including what each dataset permits this public repository
to show: [docs/datasets.md §5](docs/datasets.md#5-licence-consequences-for-a-public-repository).

This is a description of how the project treats these licences, not legal
advice; the licence texts themselves govern.
