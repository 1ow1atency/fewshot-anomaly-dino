"""The sweep file: schema, validation and expansion into individual runs.

A sweep file names one base config and a grid::

    sweep_version: 1
    name: sanity_anomalydino_448        # [a-z0-9_]+; the output directory name
    purpose: sanity_check               # must equal the base config's purpose
    base_config: configs/fewshot/anomalydino_default.yaml
    dataset: mvtec                      # the config's run.dataset value
    categories: [bottle, cable]
    k: [1, 2, 4, 8, 16]
    seeds: [0, 1, 2]                    # draw seeds, or run indices for anomalydino_slice
    overrides: {}                       # dotted config path -> value, every run
    variants:                           # at least one; each its own results label
      - name: default
        overrides: {}
    disk: {max_cache_gb: 12, clear_category_cache: true}
    mlflow: {enabled: false, tracking_dir: results/mlflow}
    output: {sweep_root: results/sweeps}
    requires_passed: []                 # verdict files that must be a PASS for this code

Every key is required: a sweep has no hidden defaults (CLAUDE.md §3). Unknown
keys are refused, so a typo cannot silently fall back to a default.

Overrides may only replace keys that already exist in the base config, so a
misspelt path is an error rather than a new, ignored key. They may not change
``purpose`` (the sweep's purpose is checked against it), the ``run`` cell
(``dataset``, ``category``, ``k``, ``seed``: the grid sets those) or
``output.results_root`` (the sweep puts results under its own directory). A
path set both sweep-wide and by a variant is refused as ambiguous.

Each run of the grid becomes a complete config, written to
``{sweep_root}/{name}/configs/{variant}/{category}/k{k}_seed{seed}.yaml``
(``{name}-exploratory`` for an exploratory sweep). That
file is what the run's results cite and hash, exactly as a hand-written config
would be.

``requires_passed`` lists verdict files written by ``scripts/compare_sanity.py``
(``results/reports/<sweep>.json``). The runner refuses to start, even a dry
run, unless each is a PASS under an approved criterion for the same code
(:func:`fsad.eval.sanity.check_passed_report`). This is how stage B of the
sanity check, which scores the held-out test sets, waits for stage A.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from fsad.utils.provenance import repo_root, sha256_file, sha256_text
from fsad.utils.purpose import validate_purpose

__all__ = [
    "SWEEP_VERSION",
    "ExpandedRun",
    "SweepSpecError",
    "SweepSpec",
    "apply_overrides",
    "expand",
    "load_sweep",
]

SWEEP_VERSION = 1

_NAME = re.compile(r"^[a-z0-9_]+$")
_TOP_KEYS = {"sweep_version", "name", "purpose", "base_config", "dataset", "categories", "k",
             "seeds", "overrides", "variants", "disk", "mlflow", "output", "requires_passed"}
_DISK_KEYS = {"max_cache_gb", "clear_category_cache"}
_MLFLOW_KEYS = {"enabled", "tracking_dir"}
_OUTPUT_KEYS = {"sweep_root"}
_VARIANT_KEYS = {"name", "overrides"}
#: Config paths a sweep sets itself and overrides may not touch.
FORBIDDEN_OVERRIDES = ("purpose", "run.dataset", "run.category", "run.k", "run.seed",
                       "output.results_root")


class SweepSpecError(ValueError):
    """The sweep file is malformed or asks for something the rules forbid."""


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else repo_root() / p


def _keys(where: str, got: Mapping[str, Any], expected: set[str]) -> None:
    if not isinstance(got, Mapping):
        raise SweepSpecError(f"{where} must be a mapping")
    missing, unknown = expected - set(got), set(got) - expected
    if missing or unknown:
        raise SweepSpecError(f"{where}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")


def _int_list(where: str, value: Any, *, minimum: int) -> tuple[int, ...]:
    if (not isinstance(value, list) or not value
            or any(isinstance(v, bool) or not isinstance(v, int) or v < minimum for v in value)):
        raise SweepSpecError(f"{where} must be a non-empty list of ints >= {minimum}, got {value!r}")
    if len(set(value)) != len(value):
        raise SweepSpecError(f"{where} has duplicates: {value!r}")
    return tuple(value)


def _overrides(where: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise SweepSpecError(f"{where} must be a mapping of dotted config paths to values")
    for path in value:
        if not isinstance(path, str) or not path:
            raise SweepSpecError(f"{where}: invalid path {path!r}")
        if any(path == f or path.startswith(f + ".") or f.startswith(path + ".")
               for f in FORBIDDEN_OVERRIDES):
            raise SweepSpecError(
                f"{where}: {path!r} may not be overridden; the sweep sets "
                f"{', '.join(FORBIDDEN_OVERRIDES)} itself"
            )
    return dict(value)


@dataclass(frozen=True)
class Variant:
    name: str
    overrides: dict[str, Any]


@dataclass(frozen=True)
class SweepSpec:
    path: Path
    sha256: str
    name: str
    purpose: str
    base_config: Path
    dataset: str
    categories: tuple[str, ...]
    k: tuple[int, ...]
    seeds: tuple[int, ...]
    overrides: dict[str, Any]
    variants: tuple[Variant, ...]
    max_cache_gb: float
    clear_category_cache: bool
    mlflow_enabled: bool
    mlflow_dir: Path
    sweep_root: Path
    requires_passed: tuple[Path, ...] = ()

    def directory_for(self, exploratory: bool) -> Path:
        """``{sweep_root}/{name}``, or ``{sweep_root}/{name}-exploratory`` for an
        exploratory sweep. The second is git-ignored, so exploratory output can
        never be committed by accident (ADR-015); the two never share files."""
        return self.sweep_root / (f"{self.name}-exploratory" if exploratory else self.name)


def load_sweep(path: Path | str) -> SweepSpec:
    """Parse and validate a sweep file. Reads the base config; writes nothing."""
    path = _resolve(path)
    raw = yaml.safe_load(path.read_text())
    _keys("sweep file", raw, _TOP_KEYS)
    if raw["sweep_version"] != SWEEP_VERSION:
        raise SweepSpecError(f"sweep_version must be {SWEEP_VERSION}, got {raw['sweep_version']!r}")
    name = raw["name"]
    if not isinstance(name, str) or not _NAME.match(name):
        raise SweepSpecError(f"name must match [a-z0-9_]+, got {name!r}")
    purpose = validate_purpose(raw["purpose"])
    if raw["dataset"] not in ("mvtec", "visa"):
        raise SweepSpecError(f"dataset must be 'mvtec' or 'visa', got {raw['dataset']!r}")
    cats = raw["categories"]
    if (not isinstance(cats, list) or not cats or len(set(cats)) != len(cats)
            or not all(isinstance(c, str) and c for c in cats)):
        raise SweepSpecError(f"categories must be a non-empty list of distinct names, got {cats!r}")
    variants_raw = raw["variants"]
    if not isinstance(variants_raw, list) or not variants_raw:
        raise SweepSpecError("variants must be a non-empty list")
    variants = []
    for i, v in enumerate(variants_raw):
        _keys(f"variants[{i}]", v, _VARIANT_KEYS)
        if not isinstance(v["name"], str) or not _NAME.match(v["name"]):
            raise SweepSpecError(f"variants[{i}].name must match [a-z0-9_]+, got {v['name']!r}")
        variants.append(Variant(v["name"], _overrides(f"variants[{i}].overrides", v["overrides"])))
    if len({v.name for v in variants}) != len(variants):
        raise SweepSpecError("variant names must be distinct")
    shared = _overrides("overrides", raw["overrides"])
    for v in variants:
        both = set(shared) & set(v.overrides)
        if both:
            raise SweepSpecError(f"variant {v.name!r} and the sweep both set {sorted(both)}")
    _keys("disk", raw["disk"], _DISK_KEYS)
    limit = raw["disk"]["max_cache_gb"]
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit <= 0:
        raise SweepSpecError(f"disk.max_cache_gb must be a positive number, got {limit!r}")
    if not isinstance(raw["disk"]["clear_category_cache"], bool):
        raise SweepSpecError("disk.clear_category_cache must be true or false")
    _keys("mlflow", raw["mlflow"], _MLFLOW_KEYS)
    if not isinstance(raw["mlflow"]["enabled"], bool):
        raise SweepSpecError("mlflow.enabled must be true or false")
    _keys("output", raw["output"], _OUTPUT_KEYS)
    gates = raw["requires_passed"]
    if not isinstance(gates, list) or not all(isinstance(g, str) and g.endswith(".json") for g in gates):
        raise SweepSpecError(f"requires_passed must be a list of verdict .json paths, got {gates!r}")

    base = _resolve(raw["base_config"])
    base_cfg = yaml.safe_load(base.read_text())
    if base_cfg.get("purpose") != purpose:
        raise SweepSpecError(
            f"the sweep's purpose {purpose!r} differs from the base config's "
            f"{base_cfg.get('purpose')!r}; overrides may not change a purpose"
        )
    return SweepSpec(
        path=path, sha256=sha256_file(path), name=name, purpose=purpose, base_config=base,
        dataset=raw["dataset"], categories=tuple(cats),
        k=_int_list("k", raw["k"], minimum=1), seeds=_int_list("seeds", raw["seeds"], minimum=0),
        overrides=shared, variants=tuple(variants), max_cache_gb=float(limit),
        clear_category_cache=raw["disk"]["clear_category_cache"],
        mlflow_enabled=raw["mlflow"]["enabled"], mlflow_dir=_resolve(raw["mlflow"]["tracking_dir"]),
        sweep_root=_resolve(raw["output"]["sweep_root"]),
        requires_passed=tuple(_resolve(g) for g in gates),
    )


def apply_overrides(cfg: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of ``cfg`` with each dotted path replaced. Paths must exist."""
    out = copy.deepcopy(dict(cfg))
    for path, value in overrides.items():
        node = out
        *parents, leaf = path.split(".")
        for i, part in enumerate(parents):
            if not isinstance(node, dict) or part not in node:
                raise SweepSpecError(f"override {path!r}: {'.'.join(parents[:i + 1])!r} is not in the base config")
            node = node[part]
        if not isinstance(node, dict) or leaf not in node:
            raise SweepSpecError(f"override {path!r}: no such key in the base config")
        node[leaf] = copy.deepcopy(value)
    return out


@dataclass(frozen=True)
class ExpandedRun:
    """One cell of the grid: a complete config and the file it will live in."""

    variant: str
    category: str
    k: int
    seed: int
    cfg: dict[str, Any]
    config_path: Path
    config_text: str

    @property
    def config_sha256(self) -> str:
        return sha256_text(self.config_text)


def expand(spec: SweepSpec, *, exploratory: bool = False) -> list[ExpandedRun]:
    """Every run of the grid, in execution order: category, variant, k, seed.

    Category is outermost so a category's feature cache can be cleared as soon
    as its last run finishes.
    """
    base_cfg = yaml.safe_load(spec.base_config.read_text())
    runs = []
    for category in spec.categories:
        for variant in spec.variants:
            cfg_v = apply_overrides(apply_overrides(base_cfg, spec.overrides), variant.overrides)
            for k in spec.k:
                for seed in spec.seeds:
                    cfg = copy.deepcopy(cfg_v)
                    cfg["run"].update(dataset=spec.dataset, category=category, k=k, seed=seed)
                    path = (spec.directory_for(exploratory) / "configs" / variant.name / category
                            / f"k{k}_seed{seed}.yaml")
                    text = (
                        f"# Generated by scripts/run_sweep.py from {spec.path.name} "
                        f"(sha256 {spec.sha256}), variant {variant.name!r}.\n"
                        "# Do not edit: the results of this run cite this file by hash.\n"
                        + yaml.safe_dump(cfg, sort_keys=False)
                    )
                    runs.append(ExpandedRun(variant.name, category, k, seed, cfg, path, text))
    return runs
