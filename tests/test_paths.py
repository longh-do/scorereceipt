"""Tests for scorereceipt.paths (temporary folders only)."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from scorereceipt import paths
from scorereceipt.paths import (
    WORKSPACE_ENV,
    ExperimentDirs,
    experiment_dirs,
    results_root,
    valid_thread,
    workspace_root,
)


def make_workspace(folder: Path, *subfolders: str) -> Path:
    """Create ``folder`` with the given sub-folders, e.g. ``"harness"`` and ``"results"``."""
    folder.mkdir(parents=True)
    for name in subfolders:
        (folder / name).mkdir(parents=True)
    return folder.resolve()


@pytest.fixture(autouse=True)
def no_workspace_override(monkeypatch):
    monkeypatch.delenv(WORKSPACE_ENV, raising=False)


# ---- threads -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("thread", ["T01", "T09", "T10", "T42", "T99"])
def test_valid_thread_accepts_t01_to_t99(thread):
    assert valid_thread(thread) is True


@pytest.mark.parametrize(
    "thread", ["T00", "T100", "T1", "t01", "T0a", " T01", "T01\n", "01", "", "x/T01", None]
)
def test_valid_thread_rejects_everything_else(thread):
    assert valid_thread(thread) is False


# ---- workspace ---------------------------------------------------------------------------------------------


def test_workspace_root_prefers_the_environment_variable(tmp_path, monkeypatch):
    chosen = make_workspace(tmp_path / "chosen")
    elsewhere = make_workspace(tmp_path / "elsewhere", "harness", "results")
    monkeypatch.setenv(WORKSPACE_ENV, str(chosen))
    assert workspace_root() == chosen
    assert workspace_root(elsewhere / "harness") == chosen  # the variable also beats an explicit start


@pytest.mark.parametrize("marker", ["results", "papers"])
def test_workspace_root_walks_up_to_the_folder_with_harness_and_results_or_papers(tmp_path, marker):
    workspace = make_workspace(tmp_path / "ws", "harness/scorereceipt/probes", marker)
    assert workspace_root(workspace / "harness" / "scorereceipt" / "probes") == workspace
    assert workspace_root(workspace) == workspace


def test_workspace_root_picks_the_nearest_workspace(tmp_path):
    outer = make_workspace(tmp_path / "outer", "harness", "results")
    inner = make_workspace(outer / "results" / "copy", "harness", "papers")
    assert workspace_root(inner / "harness") == inner
    assert workspace_root(outer / "harness") == outer


def test_without_a_workspace_the_current_directory_is_used(tmp_path, monkeypatch):
    only_harness = make_workspace(tmp_path / "a", "harness")
    no_harness = make_workspace(tmp_path / "b", "results", "papers")
    elsewhere = make_workspace(tmp_path / "elsewhere")
    monkeypatch.chdir(elsewhere)
    for start in (only_harness / "harness", no_harness / "results"):  # neither is a workspace
        assert workspace_root(start) == elsewhere.resolve()


def test_without_a_thread_results_go_straight_under_results(tmp_path):
    assert results_root(None, tmp_path) == tmp_path / "results"
    assert experiment_dirs(None, "demo", root=tmp_path).jobs == tmp_path / "results" / "demo" / "jobs"


def test_workspace_root_starts_at_the_current_directory_and_then_at_the_package(tmp_path, monkeypatch):
    around_cwd = make_workspace(tmp_path / "cwd_ws", "harness/sub", "results")
    around_package = make_workspace(tmp_path / "package_ws", "harness/scorereceipt", "papers")
    monkeypatch.setattr(paths, "__file__", str(around_package / "harness" / "scorereceipt" / "paths.py"))

    monkeypatch.chdir(around_cwd / "harness" / "sub")
    assert workspace_root() == around_cwd

    monkeypatch.chdir(make_workspace(tmp_path / "outside"))
    assert workspace_root() == around_package


# ---- results folders ---------------------------------------------------------------------------------------


def test_results_root_is_the_thread_folder_under_results(tmp_path, monkeypatch):
    assert results_root("T07", tmp_path) == tmp_path / "results" / "T07"
    monkeypatch.setenv(WORKSPACE_ENV, str(tmp_path))
    assert results_root("T07") == tmp_path.resolve() / "results" / "T07"  # no root: the workspace


@pytest.mark.parametrize("thread", ["T00", "T7", "h0", "../T01", ""])
def test_results_root_refuses_an_invalid_thread(tmp_path, thread):
    with pytest.raises(ValueError, match="thread"):
        results_root(thread, tmp_path)


def test_experiment_dirs_names_the_folders_without_creating_anything(tmp_path):
    base = tmp_path / "results" / "T01" / "h0"
    assert experiment_dirs("T01", "h0", root=tmp_path) == ExperimentDirs(
        root=base, jobs=base / "jobs", configs=base / "configs", logs=base / "logs", queue=base / "queue"
    )
    assert list(tmp_path.iterdir()) == []


def test_experiment_dirs_creates_the_folders_on_request_and_keeps_what_is_there(tmp_path):
    dirs = experiment_dirs("T01", "h0", root=tmp_path, create=True)
    assert sorted(p.name for p in dirs.root.iterdir() if p.is_dir()) == ["configs", "jobs", "logs", "queue"]
    (dirs.queue / "STOP").write_text("")
    assert experiment_dirs("T01", "h0", root=tmp_path, create=True) == dirs
    assert (dirs.queue / "STOP").is_file()


def test_experiment_dirs_uses_the_workspace_when_no_root_is_given(tmp_path, monkeypatch):
    monkeypatch.setenv(WORKSPACE_ENV, str(tmp_path))
    assert experiment_dirs("T03", "pilot").jobs == tmp_path.resolve() / "results" / "T03" / "pilot" / "jobs"


@pytest.mark.parametrize(("thread", "experiment"), [
    ("T0", "h0"), ("T01", ""), ("T01", "."), ("T01", ".."), ("T01", "a/b"), ("T01", "/abs"), ("T01", "h0/"),
])
def test_a_bad_thread_or_experiment_name_is_refused_before_anything_is_created(tmp_path, thread, experiment):
    with pytest.raises(ValueError, match="thread|experiment"):
        experiment_dirs(thread, experiment, root=tmp_path, create=True)
    assert list(tmp_path.iterdir()) == []


def test_experiment_dirs_cannot_be_changed(tmp_path):
    dirs = experiment_dirs("T01", "h0", root=tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        dirs.jobs = tmp_path
