"""Where results live.

A *workspace* is the folder whose ``results/`` a run writes to. Everything a run writes goes below
``<workspace>/results/<thread>/<experiment>/`` (or ``<workspace>/results/<experiment>/`` when the matrix names no
thread) and nowhere else; results are never committed::

    results/T01/h0/
        jobs/       Harbor job folders, one per cell of a matrix
        configs/    the job configs handed to Harbor (they hold resolved header values: local only)
        logs/       runner and Harbor logs
        queue/      stop files: STOP (stop after the current job), KILL (interrupt now)

Typical use::

    from scorereceipt.paths import experiment_dirs

    dirs = experiment_dirs("T01", "h0", create=True)     # ExperimentDirs(root, jobs, configs, logs, queue)
    config_file = dirs.configs / "my-job.json"

How the workspace is found (``workspace_root``):

1. the ``SCORERECEIPT_WORKSPACE`` environment variable, when set; it wins over everything else;
2. otherwise the nearest folder, walking up from ``start``, that contains ``harness`` and at least one of
   ``results`` and ``papers``. Without ``start`` the walk begins at the current directory and, if that finds
   nothing, at this file (so an editable install finds the workspace it sits in from anywhere);
3. otherwise the current directory (an installed copy used from any project folder).

A thread is an optional label for who ran an experiment, ``T01`` to ``T99`` (``valid_thread``); an experiment is
one folder name.
Every function that takes ``root`` means the workspace folder and falls back to ``workspace_root()``.
Nothing here creates a folder unless ``create=True`` is passed to ``experiment_dirs``.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

WORKSPACE_ENV = "SCORERECEIPT_WORKSPACE"  # overrides auto-detection
LEGACY_WORKSPACE_ENV = "AGENTAUDIT_WORKSPACE"  # the old name, still read

_THREAD_RE = re.compile(r"T(0[1-9]|[1-9][0-9])")


def valid_thread(thread: str) -> bool:
    """True for ``"T01"`` .. ``"T99"`` and for nothing else."""
    return isinstance(thread, str) and _THREAD_RE.fullmatch(thread) is not None


def _is_workspace(folder: Path) -> bool:
    return (folder / "harness").is_dir() and ((folder / "results").is_dir() or (folder / "papers").is_dir())


def _nearest_workspace(start: Path) -> Path | None:
    """``start`` or its nearest parent that looks like a workspace."""
    start = start.resolve()
    return next((folder for folder in (start, *start.parents) if _is_workspace(folder)), None)


def workspace_root(start: Path | None = None) -> Path:
    """The workspace folder (the one that holds ``results/``), as an absolute path.

    ``SCORERECEIPT_WORKSPACE`` wins when set. Otherwise the answer is the nearest workspace at or above
    ``start``; without ``start``, at or above the current directory and then at or above this file; and when
    none is found, the current directory.
    """
    override = os.environ.get(WORKSPACE_ENV) or os.environ.get(LEGACY_WORKSPACE_ENV)
    if override:
        return Path(override).expanduser().resolve()
    starts = [Path(start)] if start is not None else [Path.cwd(), Path(__file__).parent]
    for candidate in starts:
        found = _nearest_workspace(candidate)
        if found is not None:
            return found
    return Path.cwd().resolve()


def results_root(thread: str | None, root: Path | None = None) -> Path:
    """``<workspace>/results/<thread>``, or ``<workspace>/results`` when ``thread`` is None.

    Raises ``ValueError`` when a thread is given and is not ``T01`` .. ``T99``.
    """
    base = (Path(root) if root is not None else workspace_root()) / "results"
    if thread is None:
        return base
    if not valid_thread(thread):
        raise ValueError(f"thread must be 'T01' .. 'T99' or None, got {thread!r}")
    return base / thread


@dataclass(frozen=True)
class ExperimentDirs:
    """The folders of one experiment. ``root`` is ``<workspace>/results/<thread>/<experiment>``."""

    root: Path
    jobs: Path
    configs: Path
    logs: Path
    queue: Path


def experiment_dirs(thread: str | None, experiment: str, root: Path | None = None,
                    create: bool = False) -> ExperimentDirs:
    """The folders of ``results/<thread>/<experiment>``; they are created only when ``create`` is true.

    ``experiment`` must be a single folder name, so that nothing is ever written outside the thread's results.
    """
    if not experiment or experiment == ".." or Path(experiment).name != experiment:
        raise ValueError(f"experiment must be a single folder name, got {experiment!r}")
    base = results_root(thread, root) / experiment
    dirs = ExperimentDirs(root=base, jobs=base / "jobs", configs=base / "configs", logs=base / "logs",
                          queue=base / "queue")
    if create:
        for folder in (dirs.jobs, dirs.configs, dirs.logs, dirs.queue):
            folder.mkdir(parents=True, exist_ok=True)
    return dirs
