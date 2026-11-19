"""Behaviour of scorereceipt.collect on scrubbed copies of real Harbor 0.25.0 job folders (tests/fixtures/harbor)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from scorereceipt.collect import (
    collect,
    collect_job,
    failure_cause,
    find_job_dirs,
    read_parquet,
    write_parquet,
)
from scorereceipt.schema import COLUMNS

FIX = Path(__file__).parent / "fixtures" / "harbor"


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return collect(FIX)


def row(df: pd.DataFrame, job: str, task: str) -> pd.Series:
    sel = df[(df.job_name == job) & (df.task_id == f"terminal-bench/{task}")]
    assert len(sel) == 1, (job, task, len(sel))
    return sel.iloc[0]


def test_finds_every_job_and_trial(df):
    assert sorted(p.name for p in find_job_dirs(FIX)) == ["oracle-tb21-e2b", "pilot-daytona", "pilot-e2b-haiku"]
    assert len(df) == 9
    assert df.outcome.value_counts().to_dict() == {"pass": 4, "fail": 2, "infra": 2, "running": 1}


def test_columns_follow_the_schema(df):
    assert tuple(df.columns) == COLUMNS


def test_scoring_flags(df):
    assert (df.scored == df.outcome.isin(["pass", "fail"])).all()
    assert (df.success == (df.outcome == "pass")).all()
    assert df[df.outcome == "infra"].infra_failure.all()
    assert not df[df.outcome != "infra"].infra_failure.any()


def test_oracle_rows_have_no_model(df):
    o = df[df.job_name == "oracle-tb21-e2b"]
    assert set(o.agent) == {"oracle"}
    assert o.model.isna().all()


def test_tokens_and_cost_come_from_result_json(df):
    r = row(df, "pilot-e2b-haiku", "dna-insert")
    trial = next((FIX / "pilot-e2b-haiku").glob("dna-insert__*"))
    ar = json.loads((trial / "result.json").read_text())["agent_result"]
    assert r.input_tokens == ar["n_input_tokens"]
    assert r.cached_tokens == ar["n_cache_tokens"]
    assert r.output_tokens == ar["n_output_tokens"]
    assert r.cost_usd == pytest.approx(ar["cost_usd"])
    assert r.model == "claude-haiku-5-5" and r.provider == "anthropic" and r.effort == "medium"
    assert r.n_turns == 4  # fixtures keep the first 4 agent steps


def test_exceptions_are_classified(df):
    q = row(df, "oracle-tb21-e2b", "qemu-startup")
    assert q.exception_type == "SandboxException" and q.failure_cause == "unclassified" and not q.scored
    c = row(df, "pilot-daytona", "git-leak-recovery")
    assert c.exception_type == "CancelledError" and c.failure_cause == "cancelled" and c.infra_failure


def test_running_trial_is_kept_and_can_be_dropped(df):
    assert (df.outcome == "running").sum() == 1
    assert (collect(FIX, include_running=False).outcome == "running").sum() == 0


def test_attempts_number_trials_within_a_cell(df):
    assert (df.attempt == 1).all()  # every cell in the fixtures has one trial


def test_two_trials_of_one_cell_get_attempts_1_and_2(tmp_path):
    src = FIX / "pilot-e2b-haiku"
    job = tmp_path / "job"
    shutil.copytree(src, job)
    trial = next(job.glob("dna-insert__*"))
    twin = job / "dna-insert__second"
    shutil.copytree(trial, twin)
    res = json.loads((twin / "result.json").read_text())
    res["id"] = "00000000-0000-0000-0000-000000000002"
    res["started_at"] = "2099-01-01T00:00:00Z"
    (twin / "result.json").write_text(json.dumps(res))
    d = collect(tmp_path)
    attempts = sorted(d[d.task_id == "terminal-bench/dna-insert"].attempt.tolist())
    assert attempts == [1, 2]


def test_sidecars_merge_nearest_wins(tmp_path):
    root = tmp_path / "results" / "T07" / "exp"
    shutil.copytree(FIX / "pilot-e2b-haiku", root / "jobs" / "pilot-e2b-haiku")
    (root / "scorereceipt.json").write_text(json.dumps({"paper": "P09", "seed": 9, "task_variant": "twin"}))
    (root / "jobs" / "pilot-e2b-haiku" / "scorereceipt.json").write_text(json.dumps({"seed": 2}))
    d = collect(tmp_path / "results")
    assert set(d.paper) == {"P09"} and set(d.seed) == {2} and set(d.task_variant) == {"twin"}
    assert set(d.thread) == {"T07"}  # from the results/T07/... path


def test_parquet_round_trip(tmp_path, df):
    p = write_parquet(df, tmp_path / "t.parquet")
    back = read_parquet(p)
    assert list(back.columns) == list(COLUMNS)
    assert len(back) == len(df)
    assert back.input_tokens.sum() == df.input_tokens.sum()


def test_empty_replies_are_counted(tmp_path):
    job = tmp_path / "job"
    shutil.copytree(FIX / "pilot-e2b-haiku", job)
    trial = next(job.glob("pypi-server__*"))
    traj_path = trial / "agent" / "trajectory.json"
    traj = json.loads(traj_path.read_text())
    traj["steps"].append({"step_id": 99, "source": "agent", "message": "", "metrics": {"completion_tokens": 0}})
    traj_path.write_text(json.dumps(traj))
    recs = collect_job(job)
    r = next(x for x in recs if x.task_id.endswith("pypi-server"))
    assert r.n_empty_replies == 1


@pytest.mark.parametrize("name,cause", [
    ("AgentTimeoutError", "agent_exhausted_budget"),
    ("AgentSafetyRefusalError", "agent_refused_task"),
    ("BadRequestError", "model_provider_failed"),
    ("VerifierTimeoutError", "verifier_failed"),
    ("SomethingNew", "unclassified"),
    (None, None),
])
def test_failure_cause(name, cause):
    assert failure_cause(name) == cause


def test_sandbox_capacity_errors_are_sandbox_failures():
    from scorereceipt.collect import failure_cause

    msg = ("429: Rate limit exceeded, please try again later. - you have reached the maximum number of concurrent "
           "E2B sandboxes (20).")
    assert failure_cause("RateLimitException", msg) == "sandbox_failed"
    assert failure_cause("RateLimitException") == "unclassified"
    assert failure_cause("RateLimitError", "rate_limit_error from the model host") == "model_provider_failed"
    assert failure_cause("NonZeroAgentExitCodeError", "exit 1") == "unclassified"


def test_the_guards_cost_ceiling_is_a_model_side_failure():
    from scorereceipt.collect import failure_cause

    assert failure_cause("BudgetExceededError", "trial model cost $1.50 passed the ceiling $1.50") == "agent_exhausted_budget"
    assert failure_cause("BudgetExceededError", "Budget has been exceeded! Current cost: 12") == "model_provider_failed"
    assert failure_cause("BudgetExceededError") == "model_provider_failed"
