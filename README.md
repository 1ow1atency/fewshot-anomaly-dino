# Few-Shot Industrial Anomaly Detection using DINOv2 with Cross-Domain Generalization

A detector sees only a handful of images of good parts, and then has to flag
defective parts on a production line. This project builds such a detector on
DINOv2 image features and asks how much of the performance reported for few-shot
methods comes from the method itself, and how much from which few images happen
to be picked and from configuration choices. It also asks whether a configuration
chosen on MVTec AD still works, unchanged, on a second dataset, VisA.

## Status

**No main results exist yet.** The pipeline is built and tested; the experiments
have not been run.

Built and verified:

- **Metrics** (image AUROC, pixel AUROC, AUPRO), tested against reference values
  produced by MVTec's official evaluation code.
- **Data loading and support sampling** built so test images cannot leak in:
  support images are drawn only from `train/good`, and the seed and the chosen
  file names are saved with every run.
- **A patch-kNN detector** following AnomalyDINO's conventions. Where it
  deviates, the deviation is recorded in the decision log.
- **A Kaggle pipeline:** the dataset is staged as one verified archive, and runs
  resume, record their provenance and come back to the repository by pull
  request.

Next:

1. Reproduce AnomalyDINO's few-shot MVTec AD result, against a pass criterion
   written before any run ([docs/sanity_check.md](docs/sanity_check.md)).
2. The main experiments on MVTec AD.
3. The single, one-time transfer test on VisA.
4. A small demo app.

**First measured result: precision check.** Caching features in float16 instead
of float32 changed image AUROC by at most 0.000204960 on the 0–1 scale, across 15
paired runs on MVTec AD's screw category. So float16 stays the default
([report](results/reports/precision_check.md), [ADR-018](docs/decisions.md#adr-018--the-float16-feature-cache-stays-the-default)).

Every number in this repository comes from a results file written by a script in
[scripts/](scripts/), and records its config, seed and git commit. The rules are
in [CLAUDE.md](CLAUDE.md).

## Repository guide

- [docs/research_plan_summary.md](docs/research_plan_summary.md): a one-page,
  plain-language overview of the plan. The full plan is
  [docs/research_plan.md](docs/research_plan.md).
- [docs/literature_review.md](docs/literature_review.md): related work, and what
  AnomalyDINO already establishes.
- [docs/decisions.md](docs/decisions.md): the decision log. It records what was
  decided, why, and what each decision commits the project to.
- [docs/datasets.md](docs/datasets.md): MVTec AD and VisA, their layouts and
  their licences.
- [docs/kaggle_workflow.md](docs/kaggle_workflow.md): how a run goes from a
  tagged commit to results in the repository.

## Running the tests

Python 3.13, the version on Kaggle and Colab:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -e .
pytest
```

**The tests run on a CPU and need no dataset.**
- Tests that need a GPU are skipped without one.
- Tests that need the network are skipped unless `FSAD_NETWORK_TESTS=1` is set.

To match Kaggle's library versions locally, see
[constraints-kaggle.txt](constraints-kaggle.txt).

Datasets are never committed. Real runs read the dataset location from the
`DATA_ROOT` environment variable.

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

## How this project is developed

Development uses AI coding assistance (Claude Code) under the project rules in
[CLAUDE.md](CLAUDE.md). The author makes and reviews every research decision.
