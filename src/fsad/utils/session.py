"""One Kaggle sweep session, packed into one archive however it ends (issue #13).

:func:`run_session` runs the steps notebook 02 used to run cell by cell, each
as the same script call (:func:`session_steps`):

1. environment record;
2. data staging (ADR-016);
3. dataset check;
4. feature cache in ``/tmp``;
5. restore of an earlier session's outputs;
6. dry run;
7. the sweep.

Outputs are packed into ``<out_dir>/<sweep>_outputs.tar.gz``
(:mod:`fsad.utils.outputs_archive`) at three moments:

- **while the sweep runs**, after its progress log changes, at most once per
  ``pack_every`` seconds, so a session killed at the time limit still leaves
  everything up to roughly the last finished run;
- **at the end**;
- **when a step fails** or the session is interrupted (SIGTERM or Ctrl-C).

The first failing step stops the session, and the run's exit code is that
step's. Steps run with ``PYTHONUNBUFFERED=1``, so their output reaches the
notebook as it is printed.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from fsad.utils.outputs_archive import pack_outputs
from fsad.utils.provenance import ProvenanceError, git_commit

__all__ = ["SessionConfig", "SessionInterrupted", "Step", "link_feature_cache", "run_session",
           "session_steps"]


class SessionInterrupted(BaseException):
    """SIGTERM arrived; raised so the outputs are packed on the way out."""


@dataclass(frozen=True)
class SessionConfig:
    tag: str
    sweep: Path
    dataset_dir: Path
    data_root: Path
    feature_cache: Path
    resume_from: str
    out_dir: Path
    pack_every: float = 60.0


@dataclass(frozen=True)
class Step:
    name: str
    argv: Sequence[str] = ()
    action: Callable[[], None] | None = None
    data_root: bool = False          # run with DATA_ROOT set
    watch: bool = False              # pack while it runs, as its progress log changes
    env: dict[str, str] = field(default_factory=dict)


def link_feature_cache(repo: Path, cache: Path) -> None:
    """``results/features`` -> ``cache`` (git-ignored, never saved)."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    link = Path(repo) / "results" / "features"
    if link.is_symlink() and Path(os.readlink(link)) == cache:
        return
    if link.exists() or link.is_symlink():
        raise RuntimeError(f"{link} exists and is not a link to {cache}")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(cache, target_is_directory=True)


def session_steps(cfg: SessionConfig, repo: Path, python: str = sys.executable) -> list[Step]:
    s = str(cfg.sweep)
    return [
        Step("environment record", [python, "scripts/kaggle_env.py", "report", "--tag", cfg.tag, "--sweep", s]),
        Step("stage the data", [python, "scripts/stage_mvtec.py", "prepare", "--search", str(cfg.dataset_dir),
                                "--data-root", str(cfg.data_root), "--sweep", s]),
        Step("check the data", [python, "scripts/check_datasets.py", "--dataset", "mvtec"], data_root=True),
        Step("feature cache in scratch", action=lambda: link_feature_cache(repo, cfg.feature_cache)),
        Step("restore earlier outputs", [python, "scripts/kaggle_env.py", "restore", "--from", cfg.resume_from]),
        Step("dry run", [python, "scripts/run_sweep.py", "--sweep", s, "--dry-run"], data_root=True),
        Step("sweep", [python, "scripts/run_sweep.py", "--sweep", s], data_root=True, watch=True),
    ]


def _signature(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_size, st.st_mtime_ns


def _on_sigterm(signum: int, frame: Any) -> None:
    raise SessionInterrupted(f"signal {signum}")


def run_session(
    cfg: SessionConfig,
    *,
    repo: Path,
    sweep_name: str,
    sweep_dir: Path,
    steps: Sequence[Step] | None = None,
    pack: Callable[[str], Any] | None = None,
    poll: float = 5.0,
    echo: Callable[[str], None] = lambda m: print(m, flush=True),
) -> int:
    """Run the steps, packing as described above; return the exit code."""
    repo = Path(repo)
    steps = list(steps) if steps is not None else session_steps(cfg, repo)
    progress = Path(sweep_dir) / "progress.jsonl"
    try:
        commit: str | None = git_commit(cwd=repo)
    except ProvenanceError:      # the archive only carries files; each results file has its own commit
        commit = None

    def default_pack(reason: str) -> Any:
        m = pack_outputs(repo, sweep_dir, cfg.out_dir, sweep_name=sweep_name, reason=reason,
                         extra={"git_tag": cfg.tag, "git_commit": commit,
                                "sweep_file": str(cfg.sweep)})
        echo(f"[session] packed {m['n_files']} files into {m['archive']} ({reason})")
        return m

    do_pack = pack or default_pack
    # Every step's stdout goes to a pipe (the notebook cell), where Python would
    # otherwise hold back up to 8 KB, hiding a sweep's progress until it ends.
    base_env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env = {**base_env, "DATA_ROOT": str(cfg.data_root)}

    def run_watched(step: Step) -> int:
        proc = subprocess.Popen(list(step.argv), cwd=repo, env={**env, **step.env})
        last_sig, last_pack = _signature(progress), time.monotonic()
        try:
            while True:
                try:
                    return proc.wait(timeout=poll)
                except subprocess.TimeoutExpired:
                    pass
                sig = _signature(progress)
                if sig != last_sig and time.monotonic() - last_pack >= cfg.pack_every:
                    try:
                        do_pack("progress")
                    except Exception as exc:          # the sweep goes on; the final pack will tell
                        echo(f"[session] warning: packing during the sweep failed: {exc}")
                    last_sig, last_pack = sig, time.monotonic()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()

    previous = signal.signal(signal.SIGTERM, _on_sigterm)
    code, outcome = 0, "final"
    try:
        for i, step in enumerate(steps, 1):
            echo(f"[session] step {i}/{len(steps)}: {step.name}")
            if step.action is not None:
                step.action()
                continue
            if step.watch:
                rc = run_watched(step)
            else:
                step_env = {**(env if step.data_root else base_env), **step.env}
                rc = subprocess.run(list(step.argv), cwd=repo, env=step_env).returncode
            if rc != 0:
                echo(f"[session] step {i} ({step.name}) failed with exit code {rc}; stopping")
                code, outcome = rc, "failure"
                break
    except Exception as exc:
        echo(f"[session] step failed: {type(exc).__name__}: {exc}; stopping")
        code, outcome = 1, "failure"
    except BaseException as exc:                     # SIGTERM, Ctrl-C: pack, then let it through
        echo(f"[session] stopped by {type(exc).__name__}: {exc}")
        code, outcome = 1, "failure"
        raise
    finally:
        try:
            do_pack(outcome)
        except Exception as exc:
            echo(f"[session] error: packing the outputs failed: {exc}")
            code = code or 1
        signal.signal(signal.SIGTERM, previous)
    return code
