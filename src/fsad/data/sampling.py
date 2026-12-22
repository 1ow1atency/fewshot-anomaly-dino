"""Few-shot support-set sampling, with manifests.

How a draw works
----------------
1. The **pool** is the category's ``train/good`` images, and nothing else. It is
   sorted by relative path, so the result never depends on the order a
   filesystem happens to list files in.
2. The pool is put into a **candidate order**: a permutation derived from
   ``(seed, dataset, category)``. This ordering is the shared randomness of the
   draw, and it is deliberately the same for every strategy at a given seed —
   the *common random numbers* design of ``docs/research_plan.md`` §2.6, which
   makes strategy comparisons paired rather than independent.
3. A **strategy** picks ``k`` candidates by returning their *indices* into that
   ordered pool. Returning indices rather than samples makes it structurally
   impossible for a strategy to hand back an image outside the pool — a test
   image cannot be selected because a test image is never offered.
4. The choice is validated, then a **manifest** is written. A draw that cannot
   write its manifest raises rather than returning (§2.6).

Seeds
-----
The plan fixes seeds ``1000 ... 1029`` (:data:`SEEDS`). The candidate order is
derived from ``SeedSequence([seed, h(dataset), h(category), h("order")])``,
where ``h`` is a stable 64-bit hash. Mixing in the dataset and category keeps
draws independent *across* categories while leaving them shared across
strategies; ``k`` is deliberately not mixed in. See ADR-011.

Manifests are committed to git (ADR-012) and hold only relative file names and
metadata, never image data; the schema is closed and checked before writing.

The permutation is built from the raw PCG64 bitstream, not from
``Generator.permutation``. NumPy's stability policy (NEP 19) guarantees the
bitstream, but not the algorithms behind ``Generator`` methods, which may change
between releases and would silently change every draw. Sorting raw 64-bit draws
depends only on the guaranteed part.

AnomalyDINO's slice selection (sanity checks only)
--------------------------------------------------
:class:`AnomalyDINOSliceStrategy` reproduces how AnomalyDINO picks reference
images: the ``train/good`` file names sorted, sliced by run index,
``list_images(folder)[seed*k:(seed+1)*k]`` (AnomalyDINO dd35b0f
``src/detection.py:76``, ``list_images`` at ``src/utils.py:30-32``). It ignores
the seeded candidate order, so it is neither random nor nested across ``k``,
and it is not a strategy of the research plan. It exists only so that
``sanity_check`` configs can run on exactly the images AnomalyDINO's published
numbers came from. Its constructor refuses every other purpose. The exception
and its reasons are recorded in ADR-011 (amendment of 2026-12-23).

Adding a strategy
-----------------
Implement :class:`SupportStrategy`: a ``name``, a ``requires_features`` flag, and
``select(candidates, k, rng, features)`` returning ``k`` distinct indices. The
random strategy takes the first ``k`` candidates. K-means medoids and greedy
coreset will receive per-candidate feature vectors aligned to ``candidates``,
and an ``rng`` from a separate stream for their own initialisation.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from fsad.data.samples import Sample
from fsad.utils.purpose import validate_purpose
from fsad.utils.provenance import (
    run_provenance,
    sha256_file,
    sha256_text,
    stable_int,
    utc_now_iso,
)

__all__ = [
    "SUPPORT_STRATEGIES",
    "AnomalyDINOSliceStrategy",
    "MANIFEST_FIELDS",
    "MANIFEST_SCHEMA_VERSION",
    "SEEDS",
    "ManifestConflictError",
    "ManifestError",
    "RandomStrategy",
    "RunContext",
    "SupportDraw",
    "SupportStrategy",
    "candidate_order",
    "draw_support",
    "draw_supports",
    "make_strategy",
    "manifest_path",
    "strategy_rng",
]

#: ``docs/research_plan.md`` §2.6: seeds 1000-1029, shared across strategies.
SEEDS: tuple[int, ...] = tuple(range(1000, 1030))

MANIFEST_SCHEMA_VERSION = 1

#: Every key a manifest has -- no more, no fewer. Manifests are committed to git
#: (ADR-012), so they hold file names and metadata only, never image data;
#: :func:`_validate_manifest` enforces this before anything is written.
MANIFEST_FIELDS: frozenset[str] = frozenset({
    "schema_version", "dataset", "category", "k", "strategy", "seed",
    "support_files", "support_order", "support_sha256", "pool_size",
    "pool_sha256", "backbone", "resolution", "masking", "config_path",
    "config_sha256", "git_commit", "git_dirty", "exploratory", "numpy_version",
    "seed_scheme", "created_utc",
})

#: Backstop against anything bulky (an encoded image, a feature vector) being
#: smuggled into a string field. Real values are paths, hashes and short labels.
_MAX_MANIFEST_STRING = 1024

_SEED_SCHEME = (
    "candidate order: argsort of PCG64(SeedSequence([seed, h(dataset), "
    "h(category), h('order')])).random_raw(n) over the pool sorted by relpath; "
    "strategy rng: same entropy with h('strategy'); h = first 8 bytes of "
    "SHA-256, big-endian"
)


class ManifestError(RuntimeError):
    """A manifest could not be written; the draw is therefore not usable."""


class ManifestConflictError(ManifestError):
    """A manifest already exists for this draw and records a different support.

    The same ``(dataset, category, k, strategy, seed)`` must always produce the
    same support. A conflict means either non-determinism or a dataset copy whose
    training pool has changed — both of which must be investigated, not
    overwritten.
    """


@runtime_checkable
class SupportStrategy(Protocol):
    """A way of choosing ``k`` support images from a candidate pool."""

    name: str
    requires_features: bool

    def select(
        self,
        candidates: Sequence[Sample],
        k: int,
        rng: np.random.Generator,
        features: np.ndarray | None = None,
    ) -> Sequence[int]:
        """Return ``k`` distinct indices into ``candidates``.

        ``candidates`` arrive in the seeded candidate order. ``features``, when
        supplied, is ``(len(candidates), dim)`` and aligned to ``candidates``.
        """
        ...


class RandomStrategy:
    """Uniformly random support: the first ``k`` of the seeded candidate order.

    Because the candidate order is already a uniformly random permutation, its
    first ``k`` entries are a uniformly random ``k``-subset. Taking them, rather
    than drawing afresh, is what makes the draws **nested across k**: at a given
    seed the 1-shot support is contained in the 2-shot support, and so on. That
    turns comparisons across ``k`` into paired comparisons too.
    """

    name = "random"
    requires_features = False

    def select(
        self,
        candidates: Sequence[Sample],
        k: int,
        rng: np.random.Generator,
        features: np.ndarray | None = None,
    ) -> list[int]:
        return list(range(k))


class AnomalyDINOSliceStrategy:
    """AnomalyDINO's reference-image selection, for ``sanity_check`` runs only.

    AnomalyDINO picks the reference images of run ``seed`` as
    ``list_images(f"{data_root}/{object}/train/good/")[seed*k:(seed+1)*k]``
    (dd35b0f ``src/detection.py:70-76``), where ``list_images`` is the file names
    sorted with Python's ``sorted`` (``src/utils.py:30-32``). The paper states the
    same in section 4, footnote 4 (arXiv 2405.14529v3): the three runs use "the
    first k, second k and third k train samples".

    Here the run index is the draw's ``seed``. The pool is ordered by file name
    with ``sorted``, exactly as ``list_images`` orders it, and the strategy
    returns the indices of that slice into the seeded candidates, so
    :func:`draw_support` validates and records it like any other draw.

    Differences from AnomalyDINO, both deliberate:

    - A slice that runs past the end of the pool raises. AnomalyDINO prints a
      warning and continues with fewer than ``k`` images (``src/detection.py:80-81``),
      which would no longer be a ``k``-shot run. On MVTec AD the largest slice of
      the published grid (``k`` = 16, run 2) ends at image 48, and the smallest
      ``train/good`` pool (toothbrush) holds 60.
    - Two pool images with the same file name raise, because the sort order
      would then depend on the directory. In AnomalyDINO all images sit in one
      folder, so this cannot happen there.

    Raises:
        ValueError: ``purpose`` is not ``sanity_check`` (ADR-011 amendment), or
            ``run_index`` is not a non-negative int.
    """

    name = "anomalydino_slice"
    requires_features = False
    seed_scheme = (
        "AnomalyDINO slice (sanity_check only, ADR-011 amendment): train/good "
        "file names sorted with Python sorted(), slice [seed*k:(seed+1)*k], as "
        "list_images(...)[seed*k:(seed+1)*k] at AnomalyDINO dd35b0f "
        "src/detection.py:76; the seeded candidate order is not used"
    )

    def __init__(self, run_index: int, *, purpose: str) -> None:
        if validate_purpose(purpose) != "sanity_check":
            raise ValueError(
                f"support strategy {self.name!r} is allowed only for purpose "
                f"'sanity_check', not {purpose!r}. It reproduces AnomalyDINO's "
                "fixed file slices and is not a random draw, so it can never back "
                "an experiment (ADR-011 amendment)."
            )
        _validate_seed(run_index)
        self.run_index = run_index

    def select(
        self,
        candidates: Sequence[Sample],
        k: int,
        rng: np.random.Generator,
        features: np.ndarray | None = None,
    ) -> list[int]:
        names = [Path(s.relpath).name for s in candidates]
        if len(set(names)) != len(names):
            raise ValueError(
                f"{self.name}: the train/good pool has repeated file names, so "
                "AnomalyDINO's order by file name is not defined"
            )
        by_name = sorted(range(len(candidates)), key=names.__getitem__)
        start, stop = self.run_index * k, (self.run_index + 1) * k
        if stop > len(by_name):
            raise ValueError(
                f"{self.name}: run {self.run_index} with k={k} needs images "
                f"{start}..{stop - 1} of a {len(by_name)}-image train/good pool. "
                "AnomalyDINO would continue with fewer than k images "
                "(src/detection.py:80-81); this is refused here."
            )
        return by_name[start:stop]


#: Names a config's ``support.strategy`` may take; see :func:`make_strategy`.
SUPPORT_STRATEGIES: tuple[str, ...] = ("random", AnomalyDINOSliceStrategy.name)


def make_strategy(name: str, *, purpose: str, seed: int) -> SupportStrategy:
    """The strategy a config names, checked against the run's ``purpose``.

    ``random`` is allowed for every purpose. ``anomalydino_slice`` is allowed
    only for ``sanity_check`` and uses ``seed`` as AnomalyDINO's run index.
    """
    validate_purpose(purpose)
    if name == "random":
        return RandomStrategy()
    if name == AnomalyDINOSliceStrategy.name:
        return AnomalyDINOSliceStrategy(seed, purpose=purpose)
    raise ValueError(f"support.strategy must be one of {SUPPORT_STRATEGIES}, got {name!r}")


def _entropy(dataset: str, category: str, seed: int, stream: str) -> list[int]:
    return [seed, stable_int(dataset), stable_int(category), stable_int(stream)]


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")


def candidate_order(
    pool: Sequence[Sample], *, dataset: str, category: str, seed: int
) -> list[Sample]:
    """The pool in its seeded candidate order. Identical for every strategy."""
    _validate_seed(seed)
    ordered = sorted(pool, key=lambda s: s.relpath)
    bitgen = np.random.PCG64(np.random.SeedSequence(_entropy(dataset, category, seed, "order")))
    keys = bitgen.random_raw(len(ordered))
    perm = np.argsort(keys, kind="stable")
    return [ordered[int(i)] for i in perm]


def strategy_rng(dataset: str, category: str, seed: int) -> np.random.Generator:
    """A generator for a strategy's own randomness (e.g. k-means initialisation).

    A separate stream from the candidate order, so a strategy that consumes
    random numbers cannot perturb the ordering other strategies see.
    """
    _validate_seed(seed)
    return np.random.default_rng(
        np.random.SeedSequence(_entropy(dataset, category, seed, "strategy"))
    )


@dataclass(frozen=True)
class RunContext:
    """Optional run-level provenance recorded in the manifest (research plan
    §2.6). Fields that do not apply to a draw are recorded as ``null``."""

    backbone: str | None = None
    resolution: int | None = None
    masking: bool | None = None
    config_path: Path | None = None


@dataclass(frozen=True)
class SupportDraw:
    dataset: str
    category: str
    k: int
    strategy: str
    seed: int
    samples: tuple[Sample, ...]
    """In selection order."""
    support_files: tuple[str, ...]
    """Relative paths, sorted — what the manifest records."""
    support_sha256: str
    manifest_path: Path
    manifest: dict[str, Any] = field(repr=False)


def manifest_path(
    manifest_root: Path, dataset: str, category: str, k: int, strategy: str, seed: int
) -> Path:
    """``{root}/{dataset}/{category}/k{K}_{strategy}_seed{SEED}.json`` (§2.6)."""
    return Path(manifest_root) / dataset / category / f"k{k}_{strategy}_seed{seed}.json"


def _files_sha256(relpaths: Sequence[str]) -> str:
    return sha256_text("\n".join(sorted(relpaths)))


def _validate_manifest(manifest: Mapping[str, Any]) -> None:
    """Refuse a manifest that holds anything but file names and metadata.

    Manifests are committed to a public repository (ADR-012). Image data must
    never reach one -- MVTec AD is CC BY-NC-SA and is not redistributed here --
    so the schema is closed: exactly :data:`MANIFEST_FIELDS`, and every value a
    JSON scalar or a list of short strings.
    """
    keys = set(manifest)
    if keys != MANIFEST_FIELDS:
        raise ManifestError(
            f"manifest fields differ from the schema: unexpected "
            f"{sorted(keys - MANIFEST_FIELDS)}, missing {sorted(MANIFEST_FIELDS - keys)}"
        )

    def check_str(key: str, value: str) -> None:
        if len(value) > _MAX_MANIFEST_STRING:
            raise ManifestError(
                f"manifest field {key!r} holds a {len(value)}-character string; "
                "manifests carry file names and metadata only, never image data"
            )

    for key, value in manifest.items():
        if value is None or isinstance(value, (bool, int)):
            continue
        if isinstance(value, str):
            check_str(key, value)
        elif isinstance(value, list) and all(isinstance(v, str) for v in value):
            for v in value:
                check_str(key, v)
        else:
            raise ManifestError(
                f"manifest field {key!r} has type {type(value).__name__}; only "
                "null, bool, int, str and lists of str are allowed"
            )


def _write_manifest(path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Write atomically and return the manifest that is on disk afterwards.

    - A manifest recording a different support or pool is never replaced:
      :class:`ManifestConflictError`.
    - A manifest recording the same draw is left byte-identical, because it may
      be committed (ADR-012) and committed manifests are never rewritten. The
      existing one is returned. The one exception: a clean draw replaces an
      *exploratory* manifest, never the reverse, so a debug draw can never
      displace the record behind a reported result.
    """
    if path.exists():
        try:
            existing = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ManifestError(f"existing manifest {path} is unreadable") from exc
        for key in ("support_sha256", "pool_sha256"):
            if existing.get(key) != manifest[key]:
                raise ManifestConflictError(
                    f"{path} already records a different draw ({key}: "
                    f"{existing.get(key)} vs {manifest[key]}). The same dataset, "
                    "category, k, strategy and seed must always give the same "
                    "support; this indicates non-determinism or a changed training "
                    "pool. Investigate before deleting the old manifest."
                )
        if not (existing.get("exploratory") is True and manifest["exploratory"] is False):
            return existing
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
        with os.fdopen(fd, "w") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, path)
    except OSError as exc:
        raise ManifestError(
            f"could not write support manifest {path}; a draw without a manifest "
            "is not usable (research plan 2.6)"
        ) from exc
    return manifest


def draw_support(
    reader: Any,
    category: str,
    k: int,
    seed: int,
    *,
    manifest_root: Path,
    strategy: SupportStrategy | None = None,
    features: Mapping[str, np.ndarray] | None = None,
    context: RunContext | None = None,
    exploratory: bool = False,
) -> SupportDraw:
    """Draw one support set and write its manifest.

    Args:
        reader: A dataset reader with ``name`` and ``train_good(category)``,
            i.e. :class:`~fsad.data.mvtec.MVTecAD` or :class:`~fsad.data.visa.VisA`.
        category: Category name as distributed.
        k: Number of support images.
        seed: Draw seed; normally one of :data:`SEEDS`.
        manifest_root: Directory under which manifests are written.
        strategy: Defaults to :class:`RandomStrategy`.
        features: For strategies that need them, a mapping from ``relpath`` to
            feature vector. Keyed by path rather than position, so features can
            never be misaligned with candidates.
        context: Run-level provenance for the manifest.
        exploratory: Declare this a debug/exploratory draw. Required when the
            working tree is not provably clean; the manifest is then labelled
            ``exploratory: true`` and can never back a reported result (ADR-012).

    Raises:
        ValueError: bad ``k`` or ``seed``, or an invalid strategy selection.
        ManifestError: the manifest could not be written.
        ManifestConflictError: a manifest for this draw records another support.
        DirtyTreeError: the tree is dirty or unknown and ``exploratory`` is False.
    """
    # Checked first, before any work: see run_provenance.
    provenance = run_provenance(exploratory=exploratory)
    strategy = strategy or RandomStrategy()
    if not isinstance(strategy, SupportStrategy):
        raise TypeError(f"{strategy!r} does not implement SupportStrategy")
    _validate_seed(seed)
    run_index = getattr(strategy, "run_index", seed)
    if run_index != seed:
        raise ValueError(
            f"strategy {strategy.name!r} was built for run {run_index} but the draw "
            f"is for seed {seed}; the manifest would record the wrong one"
        )
    dataset = reader.name

    pool = list(reader.train_good(category))
    offenders = [s.relpath for s in pool if not s.is_train_good]
    if offenders:
        # Defence in depth: readers should already guarantee this.
        raise ValueError(f"reader offered non-train/good images as candidates: {offenders[:3]}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive int, got {k!r}")
    if k > len(pool):
        raise ValueError(
            f"k={k} exceeds the {len(pool)} train/good images in {dataset}/{category}"
        )

    candidates = candidate_order(pool, dataset=dataset, category=category, seed=seed)

    feature_matrix: np.ndarray | None = None
    if strategy.requires_features:
        if features is None:
            raise ValueError(f"strategy {strategy.name!r} requires features")
        missing = [s.relpath for s in candidates if s.relpath not in features]
        if missing:
            raise ValueError(f"features missing for {len(missing)} candidates, e.g. {missing[0]}")
        feature_matrix = np.stack([np.asarray(features[s.relpath]) for s in candidates])

    chosen_idx = list(strategy.select(
        candidates, k, strategy_rng(dataset, category, seed), feature_matrix
    ))
    if len(chosen_idx) != k:
        raise ValueError(f"strategy {strategy.name!r} returned {len(chosen_idx)} indices, expected {k}")
    if len(set(chosen_idx)) != k:
        raise ValueError(f"strategy {strategy.name!r} returned duplicate indices")
    for i in chosen_idx:
        if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < len(candidates):
            raise ValueError(f"strategy {strategy.name!r} returned invalid index {i!r}")

    chosen = tuple(candidates[int(i)] for i in chosen_idx)
    assert all(s.is_train_good for s in chosen)  # guaranteed by construction

    support_files = tuple(sorted(s.relpath for s in chosen))
    support_sha = _files_sha256(support_files)
    ctx = context or RunContext()
    config_path = Path(ctx.config_path) if ctx.config_path is not None else None

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset": dataset,
        "category": category,
        "k": k,
        "strategy": strategy.name,
        "seed": seed,
        "support_files": list(support_files),
        "support_order": [s.relpath for s in chosen],
        "support_sha256": support_sha,
        "pool_size": len(pool),
        "pool_sha256": _files_sha256([s.relpath for s in pool]),
        "backbone": ctx.backbone,
        "resolution": ctx.resolution,
        "masking": ctx.masking,
        "config_path": str(config_path) if config_path else None,
        "config_sha256": sha256_file(config_path) if config_path else None,
        "git_commit": provenance["git_commit"],
        "git_dirty": provenance["git_dirty"],
        "exploratory": provenance["exploratory"],
        "numpy_version": np.__version__,
        "seed_scheme": getattr(strategy, "seed_scheme", _SEED_SCHEME),
        "created_utc": utc_now_iso(),
    }

    path = manifest_path(manifest_root, dataset, category, k, strategy.name, seed)
    _validate_manifest(manifest)
    manifest = _write_manifest(path, manifest)

    return SupportDraw(
        dataset=dataset, category=category, k=k, strategy=strategy.name, seed=seed,
        samples=chosen, support_files=support_files, support_sha256=support_sha,
        manifest_path=path, manifest=manifest,
    )


def draw_supports(
    reader: Any,
    category: str,
    k: int,
    *,
    manifest_root: Path,
    seeds: Sequence[int] = SEEDS,
    strategy: SupportStrategy | None = None,
    features: Mapping[str, np.ndarray] | None = None,
    context: RunContext | None = None,
    exploratory: bool = False,
) -> list[SupportDraw]:
    """One draw per seed, by default the plan's 30."""
    return [
        draw_support(
            reader, category, k, seed, manifest_root=manifest_root,
            strategy=strategy, features=features, context=context,
            exploratory=exploratory,
        )
        for seed in seeds
    ]
