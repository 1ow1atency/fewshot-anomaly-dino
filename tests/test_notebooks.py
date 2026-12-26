"""The Kaggle notebooks stay thin runners (CLAUDE.md §7): no logic, every step
fails loudly, and every script and option they call exists."""

from __future__ import annotations

import ast
import json
import re

import pytest

from fsad.utils.provenance import repo_root

ROOT = repo_root()
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
_ALLOWED_CALLS = {"subprocess.run", "os.chdir", "os.makedirs", "os.symlink"}


def _code(nb_path):
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _name(node) -> str:
    return ast.unparse(node)


def test_both_kaggle_notebooks_exist():
    assert [p.name for p in NOTEBOOKS] == ["kaggle_01_fetch_mvtec.ipynb", "kaggle_02_run_sweep.ipynb"]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_holds_no_logic(path):
    for src in _code(path):
        for node in ast.parse(src).body:
            if isinstance(node, ast.Import):
                assert {a.name for a in node.names} <= {"os", "subprocess", "sys"}
            elif isinstance(node, ast.Assign):
                target = _name(node.targets[0])
                assert re.fullmatch(r"[A-Z_]+", target) or target.startswith("os.environ["), target
                assert not any(isinstance(n, (ast.Call, ast.Lambda, ast.IfExp, ast.ListComp))
                               for n in ast.walk(node.value)), ast.unparse(node)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                assert _name(call.func) in _ALLOWED_CALLS, ast.unparse(node)
                if _name(call.func) == "subprocess.run":
                    assert any(k.arg == "check" and getattr(k.value, "value", None) is True
                               for k in call.keywords), f"no check=True: {ast.unparse(node)}"
            else:
                pytest.fail(f"{path.name}: {type(node).__name__} is logic: {ast.unparse(node)}")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_called_scripts_and_options_exist(path):
    text = "\n".join(_code(path))
    scripts = set(re.findall(r'"(scripts/[a-z_]+\.py)"', text))
    assert scripts
    for script in scripts:
        source = (ROOT / script).read_text()
        call = text[text.index(script):]
        call = call[:call.index("check=True")]
        for flag in re.findall(r'"(--[a-z][a-z-]*)"', call):
            assert f'"{flag}"' in source, f"{script} has no option {flag}"
        for sub in re.findall(r'"(check-clone|install-missing|report|restore|save-archive|prepare)"', call):
            assert f'"{sub}"' in source


def test_parameters_come_first_and_name_a_tag():
    for path in NOTEBOOKS:
        first = _code(path)[0]
        assert first.startswith("# Parameters") and 'GIT_TAG = "REPLACE-WITH-A-TAG"' in first
        assert '"--branch", GIT_TAG' in "\n".join(_code(path))
    sweep_nb = "\n".join(_code(ROOT / "notebooks" / "kaggle_02_run_sweep.ipynb"))
    default = re.search(r'SWEEP = "([^"]+)"', sweep_nb).group(1)
    assert (ROOT / default).is_file()
    fetch_nb = "\n".join(_code(ROOT / "notebooks" / "kaggle_01_fetch_mvtec.ipynb"))
    assert 'MVTEC_LICENCE_ACCEPTED = "no"' in fetch_nb               # never accepted by default


def _params(path) -> dict[str, str]:
    return dict(re.findall(r'^([A-Z_]+) = "([^"]*)"', _code(path)[0], flags=re.M))


def test_fetch_notebook_saves_the_archive_never_the_tree():
    """Kaggle keeps at most 500 output files (ADR-016): the extracted tree is
    unpacked and checked in scratch, and only the archive reaches the output."""
    path = ROOT / "notebooks" / "kaggle_01_fetch_mvtec.ipynb"
    params, text = _params(path), "\n".join(_code(path))
    assert params["OUT_DIR"].startswith("/kaggle/working/")
    for scratch in ("WORK_DIR", "SCRATCH_ROOT", "REPO_DIR"):
        assert params[scratch].startswith("/tmp/"), scratch
    assert '"--data-root", SCRATCH_ROOT' in text and '"--work-dir", WORK_DIR' in text
    assert '"--keep-archive"' in text and 'os.environ["DATA_ROOT"] = SCRATCH_ROOT' in text
    # The archive is saved only after the full integrity check of the scratch copy.
    assert text.index('"--inspect-images"') < text.index('"save-archive"')
    assert re.search(r'"--integrity-report", OUT_DIR \+ "/integrity_report.json"', text)


def test_sweep_notebook_stages_the_data_before_using_it():
    path = ROOT / "notebooks" / "kaggle_02_run_sweep.ipynb"
    params, text = _params(path), "\n".join(_code(path))
    assert params["DATA_ROOT"].startswith("/tmp/") and params["DATASET_DIR"] == "/kaggle/input"
    assert '"prepare", "--search", DATASET_DIR' in text and '"--data-root", DATA_ROOT' in text
    assert text.index('"prepare"') < text.index('os.environ["DATA_ROOT"] = DATA_ROOT') \
        < text.index('"scripts/run_sweep.py"')
