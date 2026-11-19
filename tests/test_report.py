"""report.py: tables and figure from a trial table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scorereceipt.cli import main
from scorereceipt.collect import collect, write_parquet
from scorereceipt.report import failure_table, how_ended, paired_table, score_table, write_report

FIX = Path(__file__).parent / "fixtures" / "harbor"


def _table() -> pd.DataFrame:
    """Two arms on three tasks; arm B has one sandbox failure and one refusal."""
    base = {"agent": "terminus-2", "effort": None, "outcome": "fail", "scored": True, "success": False,
            "failure_cause": None, "cost_usd": 0.1, "reward": 0.0}
    rows = []
    for task, ok_a, ok_b in [("t1", True, True), ("t2", True, False), ("t3", False, False)]:
        for seed in (1, 2):
            rows.append({**base, "model": "a", "task_id": task, "seed": seed, "success": ok_a,
                         "outcome": "pass" if ok_a else "fail", "reward": float(ok_a)})
            rows.append({**base, "model": "b", "task_id": task, "seed": seed, "success": ok_b,
                         "outcome": "pass" if ok_b else "fail", "reward": float(ok_b)})
    rows.append({**base, "model": "b", "task_id": "t3", "seed": 3, "outcome": "infra", "scored": False,
                 "failure_cause": "sandbox_failed", "cost_usd": 0.0, "reward": None})
    rows.append({**base, "model": "b", "task_id": "t2", "seed": 3, "failure_cause": "agent_refused_task"})
    rows.append({**base, "model": "b", "task_id": "t1", "seed": 4, "outcome": "running", "scored": False})
    return pd.DataFrame(rows)


def test_score_table_conventions():
    t = score_table(_table(), ["model"], n_boot=300)
    a, b = t.set_index("model").loc["a"], t.set_index("model").loc["b"]
    assert a["valid_only"] == pytest.approx(4 / 6) and a["all_attempts"] == pytest.approx(4 / 6)
    assert b["finished"] == 8 and b["scored"] == 7 and b["passed"] == 2       # the running trial is left out
    assert b["valid_only"] == pytest.approx(2 / 7) and b["all_attempts"] == pytest.approx(2 / 8)
    assert b["infra_failures"] == 1 and b["refused"] == 1
    assert 0 <= a["lo"] <= a["task_macro"] <= a["hi"] <= 1


def test_how_ended_and_failure_table():
    df = _table()
    ended = how_ended(df[df.outcome != "running"])
    assert set(ended) == {"passed", "failed", "sandbox_failed", "agent_refused_task"}
    ft = failure_table(df, ["model"]).set_index("arm")
    assert ft.loc["b", "sandbox_failed"] == 1 and ft.loc["b", "total"] == 8 and ft.loc["a", "passed"] == 4


def test_paired_table_has_holm_columns():
    pt = paired_table(_table(), ["model"], n_boot=300)
    assert len(pt) == 1 and {"p_bootstrap_holm", "p_mcnemar_holm"} <= set(pt.columns)
    # task-macro: a passes t1, t2 (2/3); b passes only t1 (t2's refusal is a scored failure) -> 1/3
    assert pt.loc[0, "n_tasks"] == 3 and pt.loc[0, "diff"] == pytest.approx(1 / 3)


def test_write_report_and_cli(tmp_path):
    paths = write_report(_table(), ["model"], tmp_path / "rep", n_boot=200)
    for name in ("scores.csv", "scores.tex", "failures.tex", "variance.csv", "paired.csv", "scores.pdf", "scores.png"):
        assert paths[name].exists() and paths[name].stat().st_size > 0
    assert "\\\\" in paths["scores.tex"].read_text()
    pq = write_parquet(collect(FIX), tmp_path / "t.parquet")
    assert main(["report", str(pq), "--by", "model", "-o", str(tmp_path / "cli"), "--n-boot", "200"]) == 0
    assert (tmp_path / "cli" / "scores.csv").exists()
