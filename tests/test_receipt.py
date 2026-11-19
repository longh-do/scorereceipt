from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scorereceipt.cli import main
from scorereceipt.collect import collect, write_parquet
from scorereceipt.endpoints import load_endpoints
from scorereceipt.receipt import build_receipt, receipt_hash, render_markdown

FIX = Path(__file__).parent / "fixtures" / "harbor"


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return collect(FIX)


def test_receipt_for_one_arm(df):
    r = build_receipt(df, where={"model": "claude-haiku-5-5"}, registry=load_endpoints(), n_boot=500)
    assert r.arm["model"] == "claude-haiku-5-5" and r.arm["effort"] == "medium"
    assert r.counts == {"trials": 3, "scored": 2, "passed": 2, "seeds": 1}  # one cancelled trial is not scored
    assert r.score["valid_only"] == 1.0
    assert r.score["all_attempts"] == pytest.approx(2 / 3)
    assert r.failures.get("cancelled") == 1
    assert r.endpoint["prices_usd_per_million"]["input"] == pytest.approx(0.1)
    text = render_markdown(r)
    assert "100.0%" in text and "66.7%" in text and r.receipt_id in text


def test_hash_is_stable_and_sensitive(df):
    sel = df[df.model == "claude-haiku-5-5"]
    assert receipt_hash(sel) == receipt_hash(sel.sample(frac=1, random_state=1))
    changed = sel.copy()
    changed.loc[changed.index[0], "reward"] = 0.0
    assert receipt_hash(changed) != receipt_hash(sel)


def test_mixed_arms_are_flagged(df):
    r = build_receipt(df[df.agent == "terminus-2"], n_boot=200)
    assert any("mix" in n for n in r.notes)


def test_no_match_raises(df):
    with pytest.raises(ValueError):
        build_receipt(df, where={"model": "nobody"})


def test_cli_receipt(tmp_path, df):
    pq = write_parquet(df, tmp_path / "t.parquet")
    out = tmp_path / "r.md"
    assert main(["receipt", str(pq), "--where", "model=claude-haiku-5-5", "-o", str(out), "--n-boot", "200"]) == 0
    assert out.read_text().startswith("# Receipt") and out.with_suffix(".json").exists()


def test_demo_runs_offline(capsys):
    assert main(["demo", "--n-boot", "200"]) == 0
    out = capsys.readouterr().out
    assert out.count("# Receipt") >= 2 and "claude-sonnet-5-5" in out


def _synthetic_trials() -> pd.DataFrame:
    """Two tasks for one arm on e2b; the 'broken' task fails every time, as does its reference solution."""
    base = {"agent": "terminus-2", "model": "m", "provider": "p", "endpoint_id": None, "effort": None,
            "sampling": None, "task_variant": "original", "sandbox": "e2b", "scored": True, "failure_cause": None,
            "exception_type": None, "input_tokens": 10, "cached_tokens": 0, "output_tokens": 5, "cost_usd": 0.01,
            "n_turns": 3, "benchmark": "tb", "benchmark_version": "1", "dataset": "d", "dataset_ref": "r",
            "task_digest": None, "harbor_version": "0.25.0", "agent_version": "2", "job_name": "j",
            "started_at": None, "ended_at": None, "quantization": None, "cost_source": "harbor", "n_empty_replies": 0}
    runs = [("tb/ok", True), ("tb/ok", False), ("tb/broken", False), ("tb/broken", False)]
    rows = [{**base, "trial_id": f"t{i}", "task_id": task, "seed": i % 2 + 1, "success": ok, "reward": float(ok),
             "outcome": "pass" if ok else "fail"} for i, (task, ok) in enumerate(runs)]
    rows += [{**base, "trial_id": f"o{j}", "task_id": task, "agent": "oracle", "model": None, "seed": 1,
              "success": task == "tb/ok", "reward": float(task == "tb/ok"), "outcome": "pass" if task == "tb/ok" else "fail"}
             for j, task in enumerate(["tb/ok", "tb/broken"])]
    return pd.DataFrame(rows)


def test_task_problems_are_itemised_and_scored_without_broken_tasks():
    from scorereceipt.matrix import Benchmark, BenchmarkRegistry, TaskDefect, TaskInfo

    trials = _synthetic_trials()
    defect = TaskDefect(kind="verifier_broken", summary="verifier cannot install its tools", excluded_from_score=True)
    elsewhere = TaskDefect(kind="environment_dependent", summary="blocked network", sandboxes=["daytona"])
    bench = Benchmark(id="tb@1", benchmark="tb", version="1", dataset="d",
                      tasks=[TaskInfo(name="tb/broken", defects=[defect]), TaskInfo(name="tb/ok", defects=[elsewhere])])
    r = build_receipt(trials, where={"agent": "terminus-2"}, benchmarks=BenchmarkRegistry({"tb@1": bench}),
                      oracle=trials, n_boot=200)
    assert [d["task"] for d in r.task_problems["documented"]] == ["tb/broken"]  # the daytona-only defect is skipped
    assert r.task_problems["reference_solution_failed"] == [{"task": "tb/broken", "sandbox": "e2b", "oracle_trials": 1}]
    assert r.score["valid_only"] == pytest.approx(0.25)
    assert r.score["without_broken_tasks"]["valid_only"] == pytest.approx(0.5)
    text = render_markdown(r)
    assert "broken (verifier_broken)" in text and "reference solution failed on e2b" in text
    assert "Without the 1 task(s) whose verifier is known to be broken: 50.0%" in text
