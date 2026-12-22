"""The pre-registered MVTec AD DEV / HELD-OUT category split.

``docs/research_plan.md`` §2.3 fixes the split by a deterministic rule, before
any experiment. The split is committed as a list in
``configs/splits/mvtec_dev_heldout.yaml`` and read from there — and every load
**re-derives it from the rule and refuses to proceed if the two disagree**. The
list and the rule therefore cannot drift apart: editing the file to move a
category raises :class:`PreRegistrationError` instead of silently changing which
categories are held out.

The rule: partition the 15 categories into 5 textures and 10 objects, sort each
group alphabetically, and assign alternately starting with DEV.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fsad.data.mvtec import MVTEC_CATEGORIES, MVTEC_OBJECTS, MVTEC_TEXTURES
from fsad.utils.provenance import repo_root

__all__ = [
    "CategorySplit",
    "PreRegistrationError",
    "SPLIT_FILE",
    "derive_mvtec_split",
    "load_mvtec_split",
]

#: Relative to the repository root.
SPLIT_FILE = Path("configs") / "splits" / "mvtec_dev_heldout.yaml"


class PreRegistrationError(ValueError):
    """The committed split does not match the pre-registered rule."""


@dataclass(frozen=True)
class CategorySplit:
    dev: tuple[str, ...]
    held_out: tuple[str, ...]

    def role_of(self, category: str) -> Literal["dev", "held_out"]:
        if category in self.dev:
            return "dev"
        if category in self.held_out:
            return "held_out"
        raise ValueError(f"{category!r} is not an MVTec AD category")


def _alternate(group: tuple[str, ...]) -> tuple[list[str], list[str]]:
    ordered = sorted(group)
    return ordered[0::2], ordered[1::2]


def derive_mvtec_split() -> CategorySplit:
    """Apply the pre-registered rule to MVTec's official category names."""
    tex_dev, tex_held = _alternate(MVTEC_TEXTURES)
    obj_dev, obj_held = _alternate(MVTEC_OBJECTS)
    return CategorySplit(
        dev=tuple(sorted(tex_dev + obj_dev)),
        held_out=tuple(sorted(tex_held + obj_held)),
    )


def load_mvtec_split(path: Path | None = None) -> CategorySplit:
    """Read the committed split and verify it against the rule.

    Raises:
        PreRegistrationError: if the file's lists are malformed, misclassify a
            texture or object, miss or duplicate a category, or disagree with
            the rule.
    """
    import yaml

    split_path = path or (repo_root() / SPLIT_FILE)
    with open(split_path) as fh:
        doc = yaml.safe_load(fh)

    try:
        dev_tex = list(doc["dev"]["textures"])
        dev_obj = list(doc["dev"]["objects"])
        held_tex = list(doc["held_out"]["textures"])
        held_obj = list(doc["held_out"]["objects"])
    except (KeyError, TypeError) as exc:
        raise PreRegistrationError(
            f"{split_path} is malformed: expected dev/held_out, each with "
            "textures and objects lists"
        ) from exc

    textures = dev_tex + held_tex
    objects = dev_obj + held_obj
    if sorted(textures) != sorted(MVTEC_TEXTURES):
        raise PreRegistrationError(
            f"{split_path}: textures {sorted(textures)} are not exactly MVTec's "
            f"five textures {sorted(MVTEC_TEXTURES)}"
        )
    if sorted(objects) != sorted(MVTEC_OBJECTS):
        raise PreRegistrationError(
            f"{split_path}: objects {sorted(objects)} are not exactly MVTec's ten "
            f"objects {sorted(MVTEC_OBJECTS)}"
        )

    committed = CategorySplit(
        dev=tuple(sorted(dev_tex + dev_obj)),
        held_out=tuple(sorted(held_tex + held_obj)),
    )
    if sorted(committed.dev + committed.held_out) != sorted(MVTEC_CATEGORIES):
        raise PreRegistrationError(f"{split_path} does not cover the 15 categories once each")

    derived = derive_mvtec_split()
    if committed != derived:
        raise PreRegistrationError(
            f"{split_path} disagrees with the pre-registered rule. Committed DEV "
            f"{list(committed.dev)}, rule gives {list(derived.dev)}. The split was "
            "fixed before any experiment (research plan 2.3, ADR-004) and must not "
            "be edited; restore the file."
        )
    return committed
