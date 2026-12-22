"""Support sampling: train/good only, deterministic per seed, manifests on disk."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from fsad.data.mvtec import MVTecAD
from fsad.data.samples import NORMAL, Sample
from fsad.data.sampling import (
    SUPPORT_STRATEGIES,
    AnomalyDINOSliceStrategy,
    MANIFEST_FIELDS,
    MANIFEST_SCHEMA_VERSION,
    SEEDS,
    ManifestConflictError,
    ManifestError,
    RandomStrategy,
    RunContext,
    SupportStrategy,
    candidate_order,
    draw_support,
    draw_supports,
    make_strategy,
    manifest_path,
    strategy_rng,
)
from fsad.data.visa import VisA
from fsad.eval.aggregate import UnreportableProvenanceError, check_provenance
from fsad.utils.provenance import DirtyTreeError, repo_root
from tests.conftest import MVTEC_LAYOUT, VISA_LAYOUT

PLAN_MANIFEST_FIELDS = {
    # docs/research_plan.md section 2.6, verbatim.
    "dataset", "category", "k", "strategy", "seed", "support_files",
    "support_sha256", "backbone", "resolution", "masking", "config_path",
    "config_sha256", "git_commit", "created_utc",
}


@pytest.fixture(autouse=True)
def clean_tree(monkeypatch):
    """Simulate a clean checkout, as on Kaggle where the repo is cloned at a
    commit. The developer's tree is usually dirty while tests run, and ADR-012
    makes a dirty tree refuse non-exploratory draws. Tests that need another
    state override this."""
    monkeypatch.setattr("fsad.utils.provenance.git_is_dirty", lambda cwd=None: False)


def _set_tree_state(monkeypatch, state):
    monkeypatch.setattr("fsad.utils.provenance.git_is_dirty", lambda cwd=None: state)


@pytest.fixture
def readers(fake_mvtec, fake_visa):
    return {
        "mvtec": MVTecAD(fake_mvtec.root),
        "visa": VisA(fake_visa.root, fake_visa.split_csv, expected_sha256=None),
    }


def _all_cases():
    for cat, (n_train, *_rest) in MVTEC_LAYOUT.items():
        yield "mvtec", cat, n_train
    for cat, (n_train, *_rest) in VISA_LAYOUT.items():
        yield "visa", cat, n_train


CASES = list(_all_cases())


def test_seeds_match_plan_and_config():
    assert SEEDS == tuple(range(1000, 1030))
    cfg = yaml.safe_load((repo_root() / "configs" / "data.yaml").read_text())["sampling"]
    assert SEEDS == tuple(range(cfg["seed_start"], cfg["seed_start"] + cfg["seed_count"]))


# ------------------------------------------------------- train/good only

@pytest.mark.parametrize(("which", "category", "n_train"), CASES)
def test_sampler_never_returns_test_images(readers, tmp_path, which, category, n_train):
    reader = readers[which]
    train_paths = {s.relpath for s in reader.samples(category, "train")}
    test_paths = {s.relpath for s in reader.samples(category, "test")}
    assert train_paths and test_paths and not train_paths & test_paths

    for k in range(1, n_train + 1):
        for seed in SEEDS:
            draw = draw_support(reader, category, k, seed, manifest_root=tmp_path)
            assert len(draw.samples) == k
            assert all(s.is_train_good for s in draw.samples)
            assert set(draw.support_files) <= train_paths
            assert not set(draw.support_files) & test_paths


def test_reader_offering_test_images_is_refused(readers, tmp_path):
    """Defence in depth: even a broken reader cannot get a test image through."""
    real = readers["mvtec"]

    class LeakyReader:
        name = "mvtec_ad"

        def train_good(self, category):
            return real.train_good(category) + real.samples(category, "test")[:1]

    with pytest.raises(ValueError, match="non-train/good"):
        draw_support(LeakyReader(), "bottle", 1, 1000, manifest_root=tmp_path)


@pytest.mark.parametrize(
    "bad",
    [[0, 0], [0], [0, 99], [-1, 0], [0.0, 1.0], [True, 0]],
    ids=["duplicate", "too-few", "out-of-range", "negative", "float", "bool"],
)
def test_invalid_strategy_selections_are_refused(readers, tmp_path, bad):
    class Bad:
        name = "bad"
        requires_features = False

        def select(self, candidates, k, rng, features=None):
            return bad

    with pytest.raises(ValueError):
        draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path, strategy=Bad())
    assert not (tmp_path / "mvtec_ad").exists()  # nothing written for a refused draw


@pytest.mark.parametrize("k", [0, -1, 7, True, 2.0])
def test_invalid_k(readers, tmp_path, k):
    with pytest.raises(ValueError):
        draw_support(readers["mvtec"], "bottle", k, 1000, manifest_root=tmp_path)


@pytest.mark.parametrize("seed", [-1, 1.5, "1000", True])
def test_invalid_seed(readers, tmp_path, seed):
    with pytest.raises(ValueError):
        draw_support(readers["mvtec"], "bottle", 1, seed, manifest_root=tmp_path)


# ------------------------------------------------------------ determinism

@pytest.mark.parametrize(("which", "category", "n_train"), CASES)
def test_deterministic_per_seed(readers, tmp_path, which, category, n_train):
    reader = readers[which]
    k = min(3, n_train)
    for seed in SEEDS[:5]:
        a = draw_support(reader, category, k, seed, manifest_root=tmp_path / "a")
        b = draw_support(reader, category, k, seed, manifest_root=tmp_path / "b")
        assert a.samples == b.samples
        assert a.support_sha256 == b.support_sha256


def test_different_seeds_give_different_supports(readers, tmp_path):
    draws = draw_supports(readers["mvtec"], "bottle", 2, manifest_root=tmp_path)
    assert len(draws) == 30
    # 15 possible 2-subsets of 6 images; 30 draws must not all coincide.
    assert len({d.support_files for d in draws}) > 5


def test_order_independent_of_filesystem_listing(readers):
    pool = readers["mvtec"].train_good("bottle")
    shuffled = pool[:]
    random.Random(7).shuffle(shuffled)
    assert shuffled != pool
    for seed in SEEDS[:5]:
        assert candidate_order(pool, dataset="mvtec_ad", category="bottle", seed=seed) == \
            candidate_order(shuffled, dataset="mvtec_ad", category="bottle", seed=seed)


def test_category_and_dataset_enter_the_seed():
    pool = [_fake_sample(i) for i in range(12)]
    base = candidate_order(pool, dataset="mvtec_ad", category="bottle", seed=1000)
    assert candidate_order(pool, dataset="mvtec_ad", category="cable", seed=1000) != base
    assert candidate_order(pool, dataset="visa", category="bottle", seed=1000) != base


def _fake_sample(i: int) -> Sample:
    return Sample(
        image_path=Path(f"/fake/{i:03d}.png"), label=0, mask_path=None,
        category="bottle", defect_type="good", split="train",
        relpath=f"bottle/train/good/{i:03d}.png",
    )


def test_golden_candidate_order():
    """Regression guard: these orderings were computed once, at the commit that
    introduced this test, with NumPy 2.1.3. They depend only on the PCG64
    bitstream and SeedSequence, which NumPy's NEP 19 policy keeps stable. If
    this fails, every support set in every past manifest has changed: find out
    why before touching the expected values."""
    pool = [_fake_sample(i) for i in range(12)]
    order = lambda seed: [  # noqa: E731
        int(s.relpath[-7:-4])
        for s in candidate_order(pool, dataset="mvtec_ad", category="bottle", seed=seed)
    ]
    assert order(1000) == [4, 11, 2, 10, 7, 1, 9, 6, 0, 3, 8, 5]
    assert order(1001) == [6, 7, 0, 10, 3, 11, 1, 9, 2, 4, 8, 5]


# ------------------------------------- common random numbers and nesting

def test_random_supports_are_nested_across_k(readers, tmp_path):
    for seed in SEEDS[:10]:
        prev: set[str] = set()
        for k in range(1, 7):
            cur = set(draw_support(readers["mvtec"], "bottle", k, seed, manifest_root=tmp_path).support_files)
            assert prev < cur
            prev = cur


def test_every_strategy_sees_the_same_candidate_order(readers, tmp_path):
    seen: dict[str, list[str]] = {}

    class Recorder:
        requires_features = False

        def __init__(self, name, pick):
            self.name, self._pick = name, pick

        def select(self, candidates, k, rng, features=None):
            seen[self.name] = [c.relpath for c in candidates]
            return self._pick(len(candidates), k)

    first = Recorder("first", lambda n, k: list(range(k)))
    last = Recorder("last", lambda n, k: list(range(n - k, n)))
    for s in (first, last):
        assert isinstance(s, SupportStrategy)
        draw_support(readers["mvtec"], "bottle", 2, 1003, manifest_root=tmp_path, strategy=s)
    assert seen["first"] == seen["last"]


def test_strategy_rng_is_a_separate_stream():
    a = strategy_rng("mvtec_ad", "bottle", 1000).random(4)
    b = strategy_rng("mvtec_ad", "bottle", 1000).random(4)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, strategy_rng("mvtec_ad", "bottle", 1001).random(4))


def test_feature_strategy_receives_aligned_features(readers, tmp_path):
    pool = readers["mvtec"].train_good("bottle")
    features = {s.relpath: np.array([float(i)]) for i, s in enumerate(sorted(pool, key=lambda s: s.relpath))}

    class Checker:
        name = "checker"
        requires_features = True

        def select(self, candidates, k, rng, features=None):
            assert features.shape == (len(candidates), 1)
            for c, f in zip(candidates, features):
                assert f[0] == feats[c.relpath][0]
            return list(range(k))

    feats = features
    draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path,
                 strategy=Checker(), features=features)

    with pytest.raises(ValueError, match="requires features"):
        draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path, strategy=Checker())
    partial = dict(list(features.items())[1:])
    with pytest.raises(ValueError, match="features missing"):
        draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path,
                     strategy=Checker(), features=partial)


# --------------------------------------------------------------- manifests

def test_manifest_contents(readers, tmp_path):
    cfg = repo_root() / "configs" / "data.yaml"
    ctx = RunContext(backbone="dinov2_vits14", resolution=448, masking=False, config_path=cfg)
    draw = draw_support(readers["mvtec"], "grid", 3, 1007, manifest_root=tmp_path, context=ctx)

    path = tmp_path / "mvtec_ad" / "grid" / "k3_random_seed1007.json"
    assert draw.manifest_path == path == manifest_path(tmp_path, "mvtec_ad", "grid", 3, "random", 1007)
    on_disk = json.loads(path.read_text())
    assert on_disk == draw.manifest

    assert PLAN_MANIFEST_FIELDS <= set(on_disk)
    assert on_disk["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert (on_disk["dataset"], on_disk["category"], on_disk["k"], on_disk["strategy"], on_disk["seed"]) == \
        ("mvtec_ad", "grid", 3, "random", 1007)
    assert on_disk["support_files"] == sorted(on_disk["support_files"]) == list(draw.support_files)
    assert sorted(on_disk["support_order"]) == on_disk["support_files"]
    assert on_disk["support_sha256"] == hashlib.sha256(
        "\n".join(on_disk["support_files"]).encode()
    ).hexdigest()
    assert all(f.startswith("grid/train/good/") for f in on_disk["support_files"])
    assert on_disk["pool_size"] == MVTEC_LAYOUT["grid"][0]
    assert on_disk["backbone"] == "dinov2_vits14" and on_disk["resolution"] == 448
    assert on_disk["masking"] is False
    assert on_disk["config_sha256"] == hashlib.sha256(cfg.read_bytes()).hexdigest()
    assert re.fullmatch(r"[0-9a-f]{40}", on_disk["git_commit"])
    assert on_disk["git_dirty"] is False and on_disk["exploratory"] is False
    assert on_disk["numpy_version"] == np.__version__
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", on_disk["created_utc"])


def test_manifest_without_context_records_nulls(readers, tmp_path):
    m = draw_support(readers["visa"], "candle", 2, 1000, manifest_root=tmp_path).manifest
    for key in ("backbone", "resolution", "masking", "config_path", "config_sha256"):
        assert m[key] is None
    assert all(f.startswith("candle/Data/Images/Normal/") for f in m["support_files"])


def test_redrawing_the_same_support_is_allowed(readers, tmp_path):
    a = draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path)
    b = draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path)
    assert a.support_files == b.support_files


def test_conflicting_manifest_is_never_overwritten(readers, tmp_path):
    draw = draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path)
    tampered = dict(draw.manifest, support_sha256="0" * 64)
    draw.manifest_path.write_text(json.dumps(tampered))
    with pytest.raises(ManifestConflictError):
        draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path)
    assert json.loads(draw.manifest_path.read_text())["support_sha256"] == "0" * 64


def test_changed_training_pool_is_a_conflict(readers, fake_mvtec, tmp_path):
    draw_support(readers["mvtec"], "bottle", 1, 1000, manifest_root=tmp_path)
    good = fake_mvtec.root / "bottle" / "train" / "good"
    (good / "999.png").write_bytes((good / "000.png").read_bytes())
    with pytest.raises(ManifestConflictError, match="pool_sha256"):
        draw_support(MVTecAD(fake_mvtec.root), "bottle", 1, 1000, manifest_root=tmp_path)


def test_unwritable_manifest_fails_the_draw(readers, tmp_path):
    blocker = tmp_path / "blocked"
    blocker.write_text("a file where a directory must go")
    with pytest.raises(ManifestError, match="could not write"):
        draw_support(readers["mvtec"], "bottle", 1, 1000, manifest_root=blocker)


def test_no_temporary_files_left_behind(readers, tmp_path):
    draw_supports(readers["mvtec"], "bottle", 2, manifest_root=tmp_path, seeds=SEEDS[:3])
    files = sorted(p.name for p in (tmp_path / "mvtec_ad" / "bottle").iterdir())
    assert files == [f"k2_random_seed{s}.json" for s in SEEDS[:3]]


def test_random_strategy_protocol():
    assert isinstance(RandomStrategy(), SupportStrategy)
    assert RandomStrategy.name == "random" and not RandomStrategy.requires_features


# ------------------------------------- manifests are committed (ADR-012)

def test_manifest_schema_is_closed(readers, tmp_path):
    m = draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path).manifest
    assert set(m) == MANIFEST_FIELDS
    assert PLAN_MANIFEST_FIELDS <= MANIFEST_FIELDS


@pytest.mark.parametrize(
    "change",
    [
        {"image": "iVBORw0KGgo="},                   # an extra field
        {"backbone": b"\x89PNG"},                    # bytes
        {"backbone": "A" * 5000},                    # an encoded image in a string
        {"support_files": ["a.png", "B" * 5000]},    # ... or in a list entry
        {"support_files": [[0, 1], [2, 3]]},         # nested data
        {"resolution": np.zeros((4, 4))},            # an array
        {"masking": {"pixels": [1, 2]}},             # a mapping
    ],
)
def test_manifest_refuses_anything_but_names_and_metadata(readers, tmp_path, change, monkeypatch):
    import fsad.data.sampling as sampling

    real = sampling._validate_manifest

    def tamper_then_validate(manifest):
        manifest.update(change)
        real(manifest)

    monkeypatch.setattr(sampling, "_validate_manifest", tamper_then_validate)
    with pytest.raises(ManifestError):
        draw_support(readers["mvtec"], "bottle", 1, 1000, manifest_root=tmp_path)
    assert not (tmp_path / "mvtec_ad").exists()


def test_missing_manifest_field_is_refused():
    from fsad.data.sampling import _validate_manifest

    manifest = {key: None for key in MANIFEST_FIELDS}
    _validate_manifest(manifest)
    del manifest["git_commit"]
    with pytest.raises(ManifestError, match="missing"):
        _validate_manifest(manifest)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_manifests_are_tracked_and_other_results_ignored():
    def ignored(rel: str) -> bool:
        # check-ignore needs no file on disk; exit 0 = ignored, 1 = not ignored.
        code = subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", rel], cwd=repo_root()
        ).returncode
        assert code in (0, 1)
        return code == 0

    assert not ignored("results/manifests/mvtec_ad/bottle/k1_random_seed1000.json")
    assert not ignored("results/README.md")
    assert ignored("results/metrics.json")
    assert ignored("results/features/bottle.npy")
    # ADR-015: clean sweep outputs and reports are committed, exploratory ones never.
    assert not ignored("results/sweeps/sanity_anomalydino_448/results/mvtec_ad/bottle/default/k1_seed0.json")
    assert not ignored("results/sweeps/sanity_anomalydino_448/progress.jsonl")
    assert not ignored("results/reports/sanity_anomalydino_448.md")
    assert ignored("results/sweeps/smoke-exploratory/progress.jsonl")
    assert ignored("results/reports/sanity_anomalydino_448-exploratory.md")
    assert ignored("results/mlflow/mlflow.db")


# ------------------------------------------- dirty trees (ADR-012)

@pytest.mark.parametrize("state", [True, None], ids=["dirty", "unknown"])
def test_dirty_or_unknown_tree_refuses_a_non_exploratory_draw(readers, tmp_path, monkeypatch, state):
    _set_tree_state(monkeypatch, state)
    with pytest.raises(DirtyTreeError, match="exploratory=True"):
        draw_support(readers["mvtec"], "bottle", 1, 1000, manifest_root=tmp_path)
    assert not tmp_path.joinpath("mvtec_ad").exists()


def test_exploratory_draw_is_labelled_and_refused_by_reporting(readers, tmp_path, monkeypatch):
    _set_tree_state(monkeypatch, True)
    draws = draw_supports(readers["mvtec"], "bottle", 1, manifest_root=tmp_path,
                          seeds=SEEDS[:3], exploratory=True)
    on_disk = [json.loads(d.manifest_path.read_text()) for d in draws]
    assert all(m["exploratory"] is True and m["git_dirty"] is True for m in on_disk)

    with pytest.raises(UnreportableProvenanceError):
        check_provenance(on_disk)
    block = check_provenance(on_disk, exploratory=True)
    assert block["exploratory"] is True and block["n_exploratory_inputs"] == 3


def test_redraw_leaves_an_existing_manifest_byte_identical(readers, tmp_path):
    first = draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path)
    before = first.manifest_path.read_bytes()
    second = draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path)
    assert second.manifest_path.read_bytes() == before
    assert second.manifest == json.loads(before)


def test_clean_draw_replaces_exploratory_manifest_but_not_the_reverse(readers, tmp_path, monkeypatch):
    _set_tree_state(monkeypatch, True)
    path = draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path,
                        exploratory=True).manifest_path
    assert json.loads(path.read_text())["exploratory"] is True

    _set_tree_state(monkeypatch, False)
    draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path)
    clean = path.read_bytes()
    assert json.loads(clean)["exploratory"] is False

    _set_tree_state(monkeypatch, True)
    draw_support(readers["mvtec"], "bottle", 2, 1000, manifest_root=tmp_path, exploratory=True)
    assert path.read_bytes() == clean


# ------------------------------------- AnomalyDINO slice (sanity checks only)

#: AnomalyDINO dd35b0f src/utils.py:10 and :30-32, transcribed.
_THEIR_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _their_reference_samples(folder: Path, k: int, seed: int) -> list[str]:
    """AnomalyDINO dd35b0f src/detection.py:76 with list_images (src/utils.py:30-32)."""
    names = sorted(f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in _THEIR_EXTENSIONS)
    return names[seed * k:(seed + 1) * k]


@pytest.mark.parametrize(("which", "category", "n_train"), CASES)
def test_slice_matches_anomalydino_on_disk(readers, fake_mvtec, fake_visa, tmp_path, which, category, n_train):
    reader = readers[which]
    if which == "mvtec":
        folder = fake_mvtec.root / category / "train" / "good"
    else:
        # AnomalyDINO reads a prepared VisA folder; build the equivalent listing.
        folder = tmp_path / "visa_train_good"
        folder.mkdir()
        for sample in reader.train_good(category):
            (folder / Path(sample.relpath).name).touch()
    for k in range(1, n_train + 1):
        for run in range(n_train // k):
            draw = draw_support(reader, category, k, run, manifest_root=tmp_path / "m",
                                strategy=AnomalyDINOSliceStrategy(run, purpose="sanity_check"))
            assert [Path(f).name for f in draw.manifest["support_order"]] == \
                _their_reference_samples(folder, k, run)
            assert all(s.is_train_good for s in draw.samples)
            assert draw.strategy == "anomalydino_slice" and draw.seed == run
            assert draw.manifest["seed_scheme"].startswith("AnomalyDINO slice (sanity_check only")


def test_slice_uses_python_string_order_not_numeric_order(tmp_path):
    """sorted() puts '10.png' before '9.png'; so must we, as AnomalyDINO does."""
    names = ["9.png", "10.png", "1.png", "100.png"]
    pool = [Sample(tmp_path / n, NORMAL, None, "c", "good", "train", f"c/train/good/{n}") for n in names]

    class Reader:
        name = "stub"

        def train_good(self, category):
            return list(reversed(pool))

    order = [draw_support(Reader(), "c", 1, run, manifest_root=tmp_path,
                          strategy=AnomalyDINOSliceStrategy(run, purpose="sanity_check")).support_files[0]
             for run in range(4)]
    assert [Path(o).name for o in order] == sorted(names) == ["1.png", "10.png", "100.png", "9.png"]


def test_slice_is_not_the_seeded_random_draw(readers, tmp_path):
    """Run 0 always takes the first k file names, whatever the seeded order says."""
    reader = readers["mvtec"]
    first = sorted(s.relpath for s in reader.train_good("bottle"))[:2]
    sliced = draw_support(reader, "bottle", 2, 0, manifest_root=tmp_path,
                          strategy=AnomalyDINOSliceStrategy(0, purpose="sanity_check"))
    assert list(sliced.support_files) == first
    assert sliced.manifest_path.name == "k2_anomalydino_slice_seed0.json"


def test_slice_past_the_end_of_the_pool_is_refused(readers, tmp_path):
    """bottle has 6 train/good images: run 2 at k=3 would need images 6..8."""
    with pytest.raises(ValueError, match="needs images 6..8"):
        draw_support(readers["mvtec"], "bottle", 3, 2, manifest_root=tmp_path,
                     strategy=AnomalyDINOSliceStrategy(2, purpose="sanity_check"))
    assert not (tmp_path / "mvtec_ad").exists()


def test_slice_refuses_repeated_file_names(tmp_path):
    pool = [Sample(tmp_path / f"{d}/000.png", NORMAL, None, "c", "good", "train", f"c/train/{d}/000.png")
            for d in ("a", "b")]

    class Reader:
        name = "stub"

        def train_good(self, category):
            return pool

    with pytest.raises(ValueError, match="repeated file names"):
        draw_support(Reader(), "c", 1, 0, manifest_root=tmp_path,
                     strategy=AnomalyDINOSliceStrategy(0, purpose="sanity_check"))


@pytest.mark.parametrize("purpose", ["experiment", "baseline", "precision_check"])
def test_slice_is_refused_for_every_purpose_but_sanity_check(purpose):
    with pytest.raises(ValueError, match="only for purpose 'sanity_check'"):
        AnomalyDINOSliceStrategy(0, purpose=purpose)
    with pytest.raises(ValueError, match="only for purpose 'sanity_check'"):
        make_strategy("anomalydino_slice", purpose=purpose, seed=0)


def test_make_strategy():
    assert SUPPORT_STRATEGIES == ("random", "anomalydino_slice")
    for purpose in ("experiment", "baseline", "sanity_check", "precision_check"):
        assert isinstance(make_strategy("random", purpose=purpose, seed=1000), RandomStrategy)
    s = make_strategy("anomalydino_slice", purpose="sanity_check", seed=2)
    assert isinstance(s, AnomalyDINOSliceStrategy) and s.run_index == 2
    assert isinstance(s, SupportStrategy)
    with pytest.raises(ValueError, match="support.strategy"):
        make_strategy("kmeans", purpose="experiment", seed=1000)
    with pytest.raises(ValueError, match="purpose"):
        make_strategy("random", purpose="demo", seed=1000)
    with pytest.raises(ValueError, match="seed"):
        AnomalyDINOSliceStrategy(-1, purpose="sanity_check")


def test_strategy_built_for_another_run_is_refused(readers, tmp_path):
    with pytest.raises(ValueError, match="built for run 1"):
        draw_support(readers["mvtec"], "bottle", 1, 0, manifest_root=tmp_path,
                     strategy=AnomalyDINOSliceStrategy(1, purpose="sanity_check"))
