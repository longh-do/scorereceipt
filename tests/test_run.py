"""Lane behaviour with a fake ``harbor`` executable (no sandboxes, no model calls)."""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from scorereceipt.budget import CostMeter
from scorereceipt.endpoints import load_endpoints

FIXTURE_REGISTRY = Path(__file__).parent / "fixtures" / "registry" / "endpoints.yaml"
from scorereceipt.matrix import Matrix, SandboxPlan, expand, load_benchmarks
from scorereceipt.paths import ExperimentDirs
from scorereceipt.run import job_state, looping_trials, provider_breaker, run_lane, write_job_files

ENV = {"ANTHROPIC_API_KEY": "dummy-key", "ANTHROPIC_WORKSPACE_ID": "workspace-test-0000"}

FAKE_HARBOR = r'''#!{python}
import json, os, sys, time
from pathlib import Path
log = Path(os.environ["FAKE_HARBOR_LOG"])
with log.open("a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\n")
mode = os.environ.get("FAKE_HARBOR_MODE", "ok")
if sys.argv[1] == "run":
    cfg = json.loads(Path(sys.argv[3]).read_text())
    job = Path(cfg["jobs_dir"]) / cfg["job_name"]
else:
    job = Path(sys.argv[4])
job.mkdir(parents=True, exist_ok=True)
(job / "config.json").write_text("{}")
trial = job / "t__1"
trial.mkdir(exist_ok=True)
(trial / "config.json").write_text("{}")
if mode == "disabled":
    (trial / "result.json").write_text(json.dumps({"finished_at": "2026-01-01T00:00:00Z", "exception_info": {
        "exception_type": "BadRequestError", "exception_message": "This organization has been disabled."}}))
    time.sleep(30)
if mode == "slow":
    time.sleep(30)
(trial / "result.json").write_text(json.dumps({"finished_at": "2026-01-01T00:00:00Z", "agent_result": {"cost_usd": 1.0}}))
(job / "result.json").write_text(json.dumps({"finished_at": "2026-01-01T00:00:00Z", "n_total_trials": 1,
    "stats": {"n_completed_trials": 1, "n_errored_trials": 0, "n_running_trials": 0, "n_pending_trials": 0}}))
'''


@pytest.fixture
def setup(tmp_path, monkeypatch):
    fake = tmp_path / "harbor"
    fake.write_text(FAKE_HARBOR.replace("{python}", sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "harbor_calls.jsonl"
    monkeypatch.setenv("FAKE_HARBOR_LOG", str(log))
    root = tmp_path / "exp"
    dirs = ExperimentDirs(root=root, jobs=root / "jobs", configs=root / "configs", logs=root / "logs", queue=root / "queue")
    for d in (dirs.jobs, dirs.configs, dirs.logs, dirs.queue):
        d.mkdir(parents=True)
    reg = load_endpoints(FIXTURE_REGISTRY)
    m = Matrix(name="t", thread="T01", benchmark="terminal-bench@2.1",
               tasks=["terminal-bench/fix-git", "terminal-bench/pypi-server"],
               endpoints=["anthropic/claude-haiku-5-5"], seeds=[1, 2], sandbox=SandboxPlan(default="e2b"))
    cells = expand(m, load_benchmarks(), reg, base_dirs=[])
    return {"fake": str(fake), "log": log, "dirs": dirs, "reg": reg, "cells": cells}


def calls(log: Path) -> list[list[str]]:
    return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


def go(s, cap=None, **kw):
    env = {**os.environ, **ENV}
    return run_lane(s["cells"], s["dirs"], s["reg"], lane="e2b", cap_usd=cap, meter=CostMeter(s["dirs"].jobs),
                    harbor_bin=s["fake"], poll_s=0, breaker_s=0, tick_s=0.05, env=env, **kw)


def test_runs_new_jobs_then_skips_done(setup):
    out = go(setup)
    assert [o.outcome for o in out] == ["exit 0", "exit 0"]
    assert [c[0] for c in calls(setup["log"])] == ["run", "run"]
    sidecar = json.loads((setup["dirs"].jobs / setup["cells"][0].job_name / "scorereceipt.json").read_text())
    assert sidecar["seed"] == 1 and sidecar["endpoint_id"] == "anthropic/claude-haiku-5-5"
    again = go(setup)
    assert [o.outcome for o in again] == ["skipped (done)", "skipped (done)"]
    assert len(calls(setup["log"])) == 2


def test_partial_job_is_resumed(setup):
    job = setup["dirs"].jobs / setup["cells"][0].job_name
    job.mkdir()
    (job / "config.json").write_text("{}")
    assert job_state(job) == "partial"
    go(setup)
    first = calls(setup["log"])[0]
    assert first[:2] == ["job", "resume"] and first[-1] == str(job)


def test_config_file_is_private(setup):
    p = write_job_files(setup["cells"][0], setup["dirs"], setup["reg"], env=ENV)
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert json.loads(p.read_text())["agents"][0]["kwargs"]["llm_kwargs"]["extra_headers"]


def test_stop_file_and_cap(setup):
    (setup["dirs"].queue / "STOP").write_text("")
    assert go(setup) == []
    (setup["dirs"].queue / "STOP").unlink()
    out = go(setup, cap=0.0)
    assert out[0].outcome == "cap reached" and out[0].stopped_lane
    assert calls(setup["log"]) == []


def test_circuit_breaker_stops_every_lane(setup, monkeypatch):
    monkeypatch.setenv("FAKE_HARBOR_MODE", "disabled")
    out = go(setup)
    assert len(out) == 1 and out[0].outcome.startswith("interrupted: circuit breaker")
    assert (setup["dirs"].queue / "STOP").exists()
    assert len(calls(setup["log"])) == 1


def test_breaker_rules(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    assert provider_breaker(job) is None
    for i, t in enumerate(["BadRequestError", "BadRequestError"]):
        d = job / f"t{i}"
        d.mkdir()
        (d / "result.json").write_text(json.dumps({"finished_at": f"2026-01-01T00:00:0{i}Z",
                                                   "exception_info": {"exception_type": t, "exception_message": "x"}}))
    assert provider_breaker(job) is None
    d = job / "t9"
    d.mkdir()
    (d / "result.json").write_text(json.dumps({"finished_at": "2026-01-01T00:00:09Z",
                                               "exception_info": {"exception_type": "BadRequestError", "exception_message": "x"}}))
    assert "3 trials in a row" in provider_breaker(job)
    running = job / "t10"
    running.mkdir()
    (running / "trial.log").write_text("... organization_on_hold ...")
    assert "refuses the account" in provider_breaker(job)


def test_breaker_stops_on_exhausted_credit(tmp_path):
    job = tmp_path / "job"
    d = job / "t1"
    d.mkdir(parents=True)
    msg = "Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing"
    (d / "result.json").write_text(json.dumps({"finished_at": "2026-01-01T00:00:01Z",
                                               "exception_info": {"exception_type": "BadRequestError",
                                                                  "exception_message": msg}}))
    assert "refuses the account" in provider_breaker(job)
    running = tmp_path / "job2" / "t2"
    running.mkdir(parents=True)
    (running / "trial.log").write_text("... Error code: 429 ... 'code': 'insufficient_quota' ...")
    assert "refuses the account" in provider_breaker(running.parent)


def test_breaker_stops_after_repeated_refusals(tmp_path):
    job = tmp_path / "job"
    for i in range(5):
        d = job / f"t{i}"
        d.mkdir(parents=True)
        exc = {"exception_type": "AgentSafetyRefusalError", "exception_message": "declined 3 times"}
        (d / "result.json").write_text(json.dumps({"finished_at": f"2026-01-01T00:00:0{i}Z", "exception_info": exc}))
        expected_none = i < 4
        assert (provider_breaker(job) is None) == expected_none
    assert "declined the task" in provider_breaker(job)
    assert provider_breaker(job, refusal_limit=6) is None
    assert provider_breaker(job, refusal_limit=None) is None


def test_looping_trials(tmp_path):
    job = tmp_path / "job"
    t = job / "t1"
    t.mkdir(parents=True)
    (t / "trial.log").write_text("Sending keys: ls\n" + "No valid JSON object found\n" * 65)
    assert looping_trials(job) and not looping_trials(job, threshold=70)  # default 60: a backstop to the agent guard
