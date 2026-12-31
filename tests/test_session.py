"""A Kaggle sweep session (issue #13): steps in order, the first failure stops
it, and the outputs are packed during the sweep, at the end and on failure."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from fsad.utils.outputs_archive import read_outputs_archive
from fsad.utils.provenance import repo_root
from fsad.utils.session import SessionConfig, Step, link_feature_cache, run_session, session_steps


def _cfg(tmp_path, **kw) -> SessionConfig:
    base = dict(tag="t", sweep=Path("sweeps/precision_check.yaml"), dataset_dir=tmp_path / "input",
                data_root=tmp_path / "data", feature_cache=tmp_path / "cache", resume_from="",
                out_dir=tmp_path / "working", pack_every=0.0)
    return SessionConfig(**{**base, **kw})


def _py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def _run(tmp_path, steps, **kw):
    repo = tmp_path / "repo"
    (repo / "results" / "sweeps" / "s").mkdir(parents=True, exist_ok=True)
    packs: list[str] = []
    code = run_session(_cfg(tmp_path), repo=repo, sweep_name="s", sweep_dir=repo / "results/sweeps/s",
                       steps=steps, pack=packs.append, poll=0.05, echo=lambda m: None, **kw)
    return code, packs, repo


def test_all_steps_run_in_order_then_one_final_pack(tmp_path):
    code, packs, repo = _run(tmp_path, [
        Step("a", _py("open('order', 'a').write('a')")),
        Step("b", _py("import os; open('order', 'a').write(os.environ['DATA_ROOT'])"), data_root=True),
    ])
    assert code == 0 and packs == ["final"]
    assert (repo / "order").read_text() == "a" + str(tmp_path / "data")


def test_a_failing_step_stops_the_session_and_still_packs(tmp_path):
    code, packs, repo = _run(tmp_path, [
        Step("ok", _py("pass")),
        Step("fails", _py("raise SystemExit(3)")),
        Step("never", _py("open('ran', 'w')")),
    ])
    assert code == 3 and packs == ["failure"] and not (repo / "ran").exists()


def test_a_failing_action_stops_the_session_and_still_packs(tmp_path):
    def boom():
        raise RuntimeError("no room")

    code, packs, _ = _run(tmp_path, [Step("boom", action=boom), Step("never", _py("raise SystemExit(9)"))])
    assert code == 1 and packs == ["failure"]


def test_an_interrupt_packs_and_is_passed_on(tmp_path):
    def interrupted():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, [Step("x", action=interrupted)])
    assert (tmp_path / "repo").exists()


def test_packs_while_the_sweep_writes_progress(tmp_path):
    writer = _py(
        "import time\n"
        "for i in range(4):\n"
        "    open('results/sweeps/s/progress.jsonl', 'a').write(str(i) + '\\n'); time.sleep(0.3)\n")
    code, packs, _ = _run(tmp_path, [Step("sweep", writer, watch=True)])
    assert code == 0 and packs[-1] == "final"
    assert packs.count("progress") >= 2


def test_a_failed_pack_during_the_sweep_does_not_stop_it(tmp_path):
    calls = []

    def flaky(reason):
        calls.append(reason)
        if reason == "progress":
            raise OSError("disk full")

    writer = _py("import time\nfor i in range(3):\n"
                 "    open('results/sweeps/s/progress.jsonl', 'a').write('x'); time.sleep(0.3)\n")
    repo = tmp_path / "repo"
    (repo / "results/sweeps/s").mkdir(parents=True)
    code = run_session(_cfg(tmp_path), repo=repo, sweep_name="s", sweep_dir=repo / "results/sweeps/s",
                       steps=[Step("sweep", writer, watch=True)], pack=flaky, poll=0.05, echo=lambda m: None)
    assert code == 0 and calls[-1] == "final" and "progress" in calls


def test_a_failed_final_pack_fails_the_session(tmp_path):
    def broken(reason):
        raise OSError("disk full")

    repo = tmp_path / "repo"
    repo.mkdir()
    code = run_session(_cfg(tmp_path), repo=repo, sweep_name="s", sweep_dir=repo / "results/sweeps/s",
                       steps=[Step("ok", _py("pass"))], pack=broken, echo=lambda m: None)
    assert code == 1


def test_default_pack_writes_one_verified_archive(tmp_path):
    repo = tmp_path / "repo"
    run_dir = repo / "results/sweeps/s"
    run_dir.mkdir(parents=True)
    (run_dir / "sweep.json").write_text("{}")
    code = run_session(_cfg(tmp_path), repo=repo, sweep_name="s", sweep_dir=run_dir,
                       steps=[Step("fails", _py("raise SystemExit(2)"))], echo=lambda m: None)
    assert code == 2
    assert [p.name for p in (tmp_path / "working").iterdir()] == ["s_outputs.tar.gz"]
    manifest, contents = read_outputs_archive(tmp_path / "working" / "s_outputs.tar.gz")
    assert manifest["reason"] == "failure" and manifest["git_tag"] == "t"
    assert list(contents) == ["results/sweeps/s/sweep.json"]


def test_feature_cache_link(tmp_path):
    link_feature_cache(tmp_path, tmp_path / "cache")
    link_feature_cache(tmp_path, tmp_path / "cache")                   # idempotent
    assert (tmp_path / "results" / "features").resolve() == (tmp_path / "cache").resolve()
    with pytest.raises(RuntimeError, match="not a link"):
        link_feature_cache(tmp_path, tmp_path / "other")


def test_session_steps_are_notebook_02s_steps_in_order(tmp_path):
    steps = session_steps(_cfg(tmp_path, resume_from="/prev/a_outputs.tar.gz"), tmp_path, python="py")
    names = [s.name for s in steps]
    assert names == ["environment record", "stage the data", "check the data", "feature cache in scratch",
                     "restore earlier outputs", "dry run", "sweep"]
    by = {s.name: s for s in steps}
    assert by["sweep"].watch and [s.name for s in steps if s.watch] == ["sweep"]
    assert all(by[n].data_root for n in ("check the data", "dry run", "sweep"))
    assert "--dry-run" in by["dry run"].argv and "--dry-run" not in by["sweep"].argv
    assert by["restore earlier outputs"].argv[-1] == "/prev/a_outputs.tar.gz"
    # Every script, subcommand and option a step uses exists.
    for s in steps:
        if not s.argv:
            continue
        source = (repo_root() / s.argv[1]).read_text()
        subcommand = [] if s.argv[2].startswith("--") else [s.argv[2]]
        for arg in subcommand + [a for a in s.argv[2:] if re.fullmatch(r"--[a-z][a-z-]*", a)]:
            assert f'"{arg}"' in source, f"{s.argv[1]} has no {arg}"


def test_script_pack_verify_restore(tmp_path, monkeypatch, capsys):
    """kaggle_env.py pack, verify and restore. Packing reads the repository's
    results/ and writes only into tmp_path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("kaggle_env", repo_root() / "scripts" / "kaggle_env.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["pack", "--sweep", "sweeps/precision_check.yaml", "--out-dir", str(tmp_path)]) == 0
    archive = tmp_path / "precision_check_outputs.tar.gz"
    assert mod.main(["verify", "--archive", str(archive)]) == 0
    assert "OK" in capsys.readouterr().out
    archive.write_bytes(archive.read_bytes()[:-8])
    assert mod.main(["verify", "--archive", str(archive)]) == 1
    assert mod.main(["restore", "--from", str(archive)]) == 1


def test_every_step_runs_unbuffered(tmp_path):
    """Steps print to a pipe; PYTHONUNBUFFERED=1 makes their output appear as it
    is printed instead of in 8 KB blocks (a sweep's progress would stay hidden)."""
    record = "import os; open({!r}, 'a').write(os.environ.get('PYTHONUNBUFFERED', '-') + '\\n')"
    out = tmp_path / "env.txt"
    code, _, _ = _run(tmp_path, [
        Step("plain", _py(record.format(str(out)))),
        Step("with data", _py(record.format(str(out))), data_root=True),
        Step("watched", _py(record.format(str(out))), watch=True),
    ])
    assert code == 0 and out.read_text().split() == ["1", "1", "1"]
