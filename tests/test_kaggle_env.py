"""Kaggle notebook helpers: clone check, install plan, environment, restore."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from fsad.utils.kaggle import (
    ReqStatus,
    check_clone,
    environment_report,
    install_plan,
    protected_constraints,
    requirement_status,
    restore_outputs,
)
from fsad.utils.provenance import repo_root


def test_cuda_local_versions_satisfy_ranges():
    assert ReqStatus("torch", "<3,>=2.5", "2.11.0+cu130").satisfied
    assert not ReqStatus("torch", "<3,>=2.5", "3.0.0").satisfied
    assert not ReqStatus("mlflow", "<4,>=3.0", None).satisfied


def test_install_plan_never_touches_the_protected_stack():
    statuses = [ReqStatus("torch", "<3,>=2.5", "2.11.0+cu130"), ReqStatus("numpy", "<3,>=2.1", "2.0.0"),
                ReqStatus("mlflow", "<4,>=3.0", None), ReqStatus("pillow", "<14,>=10.0", "11.3.0")]
    to_install, problems = install_plan(statuses)
    assert to_install == ["mlflow<4,>=3.0"]
    assert len(problems) == 1 and problems[0].startswith("numpy 2.0.0")
    assert protected_constraints(statuses) == ["torch==2.11.0+cu130", "numpy==2.0.0"]


def test_requirements_file_parses():
    names = {s.name for s in requirement_status(repo_root() / "requirements.txt")}
    assert {"torch", "numpy", "pillow", "mlflow", "pyyaml"} <= names


def test_environment_report_records_versions():
    r = environment_report("t")
    assert r["git_tag"] == "t" and r["packages"]["pillow"] and r["PIL.__version__"]
    assert set(r["torch"]) == {"version", "cuda_build", "cudnn", "cuda_available"}
    assert isinstance(r["gpus"], list)


def _git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
                   cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def tagged_clone(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not available")
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.py").write_text("x = 1\n")
    _git(src, "init", "-q")
    _git(src, "add", ".")
    _git(src, "commit", "-qm", "init")
    _git(src, "tag", "run-1")
    _git(src, "branch", "side")
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", "run-1", f"file://{src}",
                    str(tmp_path / "clone")], check=True, capture_output=True)
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", "side", f"file://{src}",
                    str(tmp_path / "branch")], check=True, capture_output=True)
    return tmp_path


def test_check_clone_accepts_a_clean_tag_checkout(tagged_clone):
    assert len(check_clone("run-1", cwd=tagged_clone / "clone")) == 40


def test_check_clone_refusals(tagged_clone):
    with pytest.raises(RuntimeError, match="no tag"):
        check_clone("run-2", cwd=tagged_clone / "clone")
    with pytest.raises(RuntimeError, match="on a branch"):
        check_clone("run-1", cwd=tagged_clone / "branch")         # same commit, but a branch
    (tagged_clone / "clone" / "a.py").write_text("x = 2\n")
    with pytest.raises(RuntimeError, match="not clean"):
        check_clone("run-1", cwd=tagged_clone / "clone")


def test_restore_copies_new_files_and_never_overwrites(tmp_path):
    src, dest = tmp_path / "prev", tmp_path / "repo"
    for rel, text in (("results/sweeps/s/progress.jsonl", "a\n"),
                      ("results/sweeps/s/results/x.json", "{}"),
                      ("results/manifests/m.json", "{}")):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(text)
    (dest / "results" / "manifests").mkdir(parents=True)
    (dest / "results" / "manifests" / "m.json").write_text("{}")       # identical: left alone
    assert restore_outputs(src, dest) == {"copied": 2, "identical": 1}
    assert (dest / "results/sweeps/s/results/x.json").read_text() == "{}"
    (dest / "results/sweeps/s/progress.jsonl").write_text("changed\n")
    (src / "results/sweeps/s/new.json").write_text("{}")
    with pytest.raises(RuntimeError, match="differ"):
        restore_outputs(src, dest)
    assert not (dest / "results/sweeps/s/new.json").exists()           # nothing copied
    with pytest.raises(RuntimeError, match="no results"):
        restore_outputs(tmp_path / "empty", dest)


def test_report_into_a_sweep_directory(tmp_path):
    import importlib.util

    import yaml

    doc = yaml.safe_load((repo_root() / "sweeps" / "precision_check.yaml").read_text())
    doc["output"] = {"sweep_root": str(tmp_path / "sweeps")}
    sweep = tmp_path / "p.yaml"
    sweep.write_text(yaml.safe_dump(doc))
    spec = importlib.util.spec_from_file_location("kaggle_env", repo_root() / "scripts" / "kaggle_env.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["report", "--tag", "t", "--sweep", str(sweep)]) == 0
    (record,) = (tmp_path / "sweeps" / "precision_check" / "environment").glob("*.json")
    assert record.name.endswith("Z.json") and '"git_tag": "t"' in record.read_text()
    assert mod.main(["restore", "--from", ""]) == 0                     # empty: nothing to do
