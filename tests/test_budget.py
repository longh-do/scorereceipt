from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scorereceipt.budget import (
    BudgetExceeded,
    CostMeter,
    TokenProfile,
    check_cap,
    estimate,
    measured_profiles,
    trial_cost,
)
from scorereceipt.matrix import Matrix, SandboxPlan, expand, load_benchmarks

HAIKU, SONNET = "anthropic/claude-haiku-5-5", "anthropic/claude-sonnet-5-5"


@pytest.fixture(scope="module")
def reg(fixture_registry):
    return fixture_registry


def test_trial_cost_by_hand(reg):
    # Sonnet 5.5: $2 in, $10 out, $0.10 cache read, $2.50 cache write per M
    p = TokenProfile(input_tokens=100_000, output_tokens=10_000, cached_share=0.8)
    expected = (80_000 * 0.10 + 20_000 * 2.50 + 10_000 * 10.0) / 1e6
    assert trial_cost(reg[SONNET], p) == pytest.approx(expected)


def test_estimate_sums_cells_and_reports_missing(reg):
    m = Matrix(name="t", thread="T01", benchmark="terminal-bench@2.1",
               tasks=["terminal-bench/fix-git", "terminal-bench/pypi-server"], endpoints=[HAIKU, SONNET],
               seeds=[1, 2], sandbox=SandboxPlan(default="e2b"))
    cells = expand(m, load_benchmarks(), reg, base_dirs=[])
    prof = TokenProfile(input_tokens=50_000, output_tokens=5_000, cached_share=0.5)
    est = estimate(cells, reg, {SONNET: prof})
    assert est.n_trials == 8
    assert est.missing_prices == [HAIKU]
    assert est.cost_usd == pytest.approx(4 * trial_cost(reg[SONNET], prof))


def frame(rows):
    base = {"scored": True, "failure_cause": None, "n_empty_replies": 0, "endpoint_id": None, "provider": "anthropic",
            "model": "claude-haiku-5-5", "cached_tokens": 0}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_measured_profiles_skip_refusal_loops_and_fill_endpoint():
    df = frame([
        {"input_tokens": 10_000, "output_tokens": 1_000, "cached_tokens": 5_000},
        {"input_tokens": 30_000, "output_tokens": 3_000, "cached_tokens": 15_000},
        {"input_tokens": 9_000_000, "output_tokens": 0, "n_empty_replies": 600},
        {"input_tokens": 20_000, "output_tokens": 0, "failure_cause": "agent_refused_task"},
        {"input_tokens": 1, "output_tokens": 1, "scored": False},
    ])
    p = measured_profiles(df)[HAIKU]
    assert p.n_trials == 2
    assert p.input_tokens == pytest.approx(20_000) and p.output_tokens == pytest.approx(2_000)
    assert p.cached_share == pytest.approx(0.5)


def make_trial(job: Path, name: str, *, finished_cost=None, running_cost=None) -> None:
    t = job / name
    (t / "agent").mkdir(parents=True)
    (t / "config.json").write_text("{}")
    (t / "trial.log").write_text("")
    if finished_cost is not None:
        (t / "result.json").write_text(json.dumps({"agent_result": {"cost_usd": finished_cost}}))
    if running_cost is not None:
        (t / "agent" / "trajectory.json").write_text(json.dumps({"final_metrics": {"total_cost_usd": running_cost}}))


def test_cost_meter(tmp_path):
    jobs = tmp_path / "jobs"
    for j in ("a", "b"):
        (jobs / j).mkdir(parents=True)
        (jobs / j / "config.json").write_text("{}")
    make_trial(jobs / "a", "t1", finished_cost=1.5)
    make_trial(jobs / "a", "t2", running_cost=0.25)
    make_trial(jobs / "b", "t3", finished_cost=None, running_cost=None)
    meter = CostMeter(jobs)
    assert meter.by_job() == {"a": pytest.approx(1.75), "b": 0.0}
    assert meter.spend() == pytest.approx(1.75)
    (tmp_path / "queue").mkdir()
    (tmp_path / "queue" / "ADJUST_USD").write_text("-0.5\n# note\n")
    assert CostMeter(jobs).spend() == pytest.approx(1.25)
    assert CostMeter(jobs, adjustment_usd=0.0).spend() == pytest.approx(1.75)


def test_check_cap():
    check_cap(9.99, 10)
    check_cap(1e9, None)
    with pytest.raises(BudgetExceeded):
        check_cap(10, 10)
