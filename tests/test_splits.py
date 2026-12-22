"""The pre-registered DEV / HELD-OUT split (research plan §2.3)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from fsad.data.mvtec import MVTEC_CATEGORIES
from fsad.data.splits import (
    SPLIT_FILE,
    PreRegistrationError,
    derive_mvtec_split,
    load_mvtec_split,
)
from fsad.utils.provenance import repo_root

# Written out by hand from docs/research_plan.md section 2.3, so the test does
# not merely compare the code with itself.
PLAN_DEV = {"carpet", "leather", "wood", "bottle", "capsule", "metal_nut", "screw", "transistor"}
PLAN_HELD_OUT = {"grid", "tile", "cable", "hazelnut", "pill", "toothbrush", "zipper"}


def test_committed_split_matches_plan():
    split = load_mvtec_split()
    assert set(split.dev) == PLAN_DEV
    assert set(split.held_out) == PLAN_HELD_OUT
    assert len(split.dev) == 8 and len(split.held_out) == 7
    assert set(split.dev) | set(split.held_out) == set(MVTEC_CATEGORIES)


def test_rule_reproduces_plan():
    split = derive_mvtec_split()
    assert set(split.dev) == PLAN_DEV and set(split.held_out) == PLAN_HELD_OUT


def test_research_plan_table_agrees():
    """Parse the table in the plan itself, so editing either side is caught."""
    text = (repo_root() / "docs" / "research_plan.md").read_text()
    dev, held = set(), set()
    for group in ("Textures", "Objects"):
        m = re.search(rf"^\| {group} \| ([^|]+) \| ([^|]+) \|$", text, re.MULTILINE)
        assert m, f"{group} row not found in research_plan.md"
        dev |= {c.strip() for c in m.group(1).split(",")}
        held |= {c.strip() for c in m.group(2).split(",")}
    assert dev == PLAN_DEV and held == PLAN_HELD_OUT


def test_role_of():
    split = load_mvtec_split()
    assert split.role_of("screw") == "dev"
    assert split.role_of("zipper") == "held_out"
    with pytest.raises(ValueError):
        split.role_of("candle")


def _tampered(tmp_path: Path, mutate) -> Path:
    doc = yaml.safe_load((repo_root() / SPLIT_FILE).read_text())
    mutate(doc)
    out = tmp_path / "split.yaml"
    out.write_text(yaml.safe_dump(doc))
    return out


def test_swapping_two_categories_is_refused(tmp_path):
    def swap(doc):
        doc["dev"]["objects"][doc["dev"]["objects"].index("screw")] = "cable"
        doc["held_out"]["objects"][doc["held_out"]["objects"].index("cable")] = "screw"

    with pytest.raises(PreRegistrationError, match="pre-registered rule"):
        load_mvtec_split(_tampered(tmp_path, swap))


def test_misclassified_texture_is_refused(tmp_path):
    def move(doc):
        doc["dev"]["textures"].remove("wood")
        doc["dev"]["objects"].append("wood")

    with pytest.raises(PreRegistrationError, match="textures"):
        load_mvtec_split(_tampered(tmp_path, move))


def test_dropped_category_is_refused(tmp_path):
    with pytest.raises(PreRegistrationError):
        load_mvtec_split(_tampered(tmp_path, lambda d: d["held_out"]["objects"].remove("pill")))


def test_malformed_file_is_refused(tmp_path):
    with pytest.raises(PreRegistrationError, match="malformed"):
        load_mvtec_split(_tampered(tmp_path, lambda d: d.pop("held_out")))
