from __future__ import annotations

import re
from pathlib import Path

import pytest

from scorereceipt.matrix import Matrix, SandboxPlan, expand, load_benchmarks, load_matrix

HARNESS = Path(__file__).resolve().parents[1]
SONNET, HAIKU = "anthropic/claude-sonnet-5-5", "anthropic/claude-haiku-5-5"
ENV = {"ANTHROPIC_API_KEY": "dummy-key", "ANTHROPIC_WORKSPACE_ID": "workspace-test-0000"}


@pytest.fixture(scope="module")
def reg(fixture_registry):
    return fixture_registry


@pytest.fixture(scope="module")
def benches():
    return load_benchmarks()


def small(**over) -> Matrix:
    base = {
        "name": "t", "thread": "T01", "paper": "P05", "benchmark": "terminal-bench@2.1",
        "tasks": ["terminal-bench/fix-git", "terminal-bench/pypi-server", "terminal-bench/sam-cell-seg",
               "terminal-bench/vulnerable-secret"],
        "exclude_tasks_by_endpoint": {SONNET: ["terminal-bench/vulnerable-secret"]},
        "agent_import_paths": {"terminus-2": "scorereceipt.agents.guarded:GuardedTerminus2"},
        "endpoints": [SONNET, HAIKU], "seeds": {SONNET: [1, 2], HAIKU: [1]},
        "sandbox": SandboxPlan(default="e2b", concurrency={"e2b": 8, "daytona": 2},
                            task_map={"terminal-bench/sam-cell-seg": {"provider": "daytona", "group": "B"}},
                            environment_kwargs={"e2b": {"sandbox_timeout_secs": 3600}}),
    }
    base.update(over)
    return Matrix(**base)


def test_benchmarks_registry(benches):
    tb21 = benches["terminal-bench@2.1"]
    assert len(tb21.tasks) == 89 and tb21.ref.startswith("sha256:")
    assert "terminal-bench/install-windows-3.11" in tb21.task_names()


def test_expand_counts_order_and_exclusions(reg, benches):
    cells = expand(small(), benches, reg, base_dirs=[])
    # seed 1: sonnet (e2b, daytona/B), haiku (e2b, daytona/B); seed 2: sonnet (e2b, daytona/B)
    assert [c.seed for c in cells] == [1, 1, 1, 1, 2, 2]
    by = {(c.endpoint_id, c.seed, c.sandbox): c for c in cells}
    assert "terminal-bench/vulnerable-secret" not in by[(SONNET, 1, "e2b")].tasks
    assert "terminal-bench/vulnerable-secret" in by[(HAIKU, 1, "e2b")].tasks
    assert by[(SONNET, 1, "daytona")].tasks == ["terminal-bench/sam-cell-seg"]
    assert by[(SONNET, 1, "daytona")].n_concurrent == 1  # never more than the tasks in the cell
    assert sum(len(c.tasks) for c in cells) == 2 * 3 + 4


def test_job_names_are_unique_and_safe(reg, benches):
    names = [c.job_name for c in expand(small(), benches, reg, base_dirs=[])]
    assert len(set(names)) == len(names)
    assert all(re.fullmatch(r"[a-z0-9.\-]+", n) for n in names)
    assert "t-claude-sonnet-5-5-terminus-2-s1-daytona-b" in names


def test_job_config(reg, benches, tmp_path):
    cell = next(c for c in expand(small(), benches, reg, base_dirs=[]) if c.sandbox == "e2b" and c.endpoint_id == SONNET)
    cfg = cell.job_config(reg, tmp_path, env=ENV)
    agent = cfg["agents"][0]
    assert agent["import_path"] == "scorereceipt.agents.guarded:GuardedTerminus2" and "name" not in agent
    assert agent["model_name"] == "anthropic/claude-sonnet-5-5"
    assert agent["kwargs"]["llm_kwargs"]["extra_headers"]["anthropic-workspace-id"] == "workspace-test-0000"
    assert agent["kwargs"]["reasoning_effort"] == "high"
    assert "temperature" not in agent["kwargs"]
    assert cfg["environment"] == {"type": "e2b", "kwargs": {"sandbox_timeout_secs": 3600}}
    assert "BadRequestError" in cfg["retry"]["exclude_exceptions"]
    assert cfg["datasets"][0]["ref"].startswith("sha256:")
    assert cfg["jobs_dir"] == str(tmp_path)
    side = cell.sidecar(reg)
    assert side["seed"] == 1 and side["endpoint_id"] == SONNET and side["benchmark_version"] == "2.1"


def test_daytona_cells_wait_longer_for_images(reg, benches, tmp_path):
    cell = next(c for c in expand(small(), benches, reg, base_dirs=[]) if c.sandbox == "daytona")
    assert cell.job_config(reg, tmp_path, env=ENV)["environment_build_timeout_multiplier"] == 6.0


def test_unknown_names_raise(reg, benches):
    with pytest.raises(KeyError):
        expand(small(endpoints=["nobody/none"], seeds=[1]), benches, reg, base_dirs=[])
    with pytest.raises(KeyError):
        expand(small(tasks=["terminal-bench/not-a-task"]), benches, reg, base_dirs=[])


def test_example_matrix(reg, benches):
    cells = expand(load_matrix(HARNESS / "matrices" / "example.yaml"), benches, reg)
    assert [c.seed for c in cells] == [1, 2] and all(c.sandbox == "e2b" and len(c.tasks) == 5 for c in cells)
    assert all(c.endpoint_id == "anthropic/claude-haiku-5-5" for c in cells)

def test_matrix_retry_settings_merge_over_the_defaults_and_keep_the_no_retry_list():
    from scorereceipt.matrix import NO_RETRY, Matrix

    m = Matrix(name="t", benchmark="terminal-bench@2.1", endpoints=["anthropic/claude-haiku-5-5"],
               retry={"max_retries": 6, "max_wait_sec": 600, "exclude_exceptions": ["MyError"]})
    assert m.retry["max_retries"] == 6 and m.retry["max_wait_sec"] == 600
    assert set(NO_RETRY) | {"MyError"} == set(m.retry["exclude_exceptions"])
    assert Matrix(name="t", benchmark="b", endpoints=["e"]).retry["max_retries"] == 3
