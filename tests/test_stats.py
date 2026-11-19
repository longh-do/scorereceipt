"""Tests for scorereceipt.stats: tables worked by hand, exact resampling distributions, seeded simulations."""

from __future__ import annotations

import math
import time
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel
from scipy.stats import binomtest

from scorereceipt import stats
from scorereceipt.collect import read_parquet, to_frame, write_parquet
from scorereceipt.schema import TrialRecord

# Three tasks with 3, 2 and 1 repeats: task pass rates 1, 1/2 and 0; 4 of the 6 trials pass.
UNEVEN = {"t1": [1, 1, 1], "t2": [1, 0], "t3": [0]}
# Three tasks with 2 repeats each: task pass rates 1, 1/2 and 0.
EVEN = {"t1": [1, 1], "t2": [1, 0], "t3": [0, 0]}
A, B = {"system": "a"}, {"system": "b"}


def arm(outcomes: dict[str, list[int]], **columns) -> pd.DataFrame:
    """Scored trials of one system: task -> the 0/1 outcomes of its repeats. Keyword columns are constant."""
    rows = [{"task_id": task, "seed": seed, "success": bool(outcome), "scored": True, **columns}
            for task, results in outcomes.items() for seed, outcome in enumerate(results)]
    return pd.DataFrame(rows)


def unscored(task: str, **columns) -> pd.DataFrame:
    """An infrastructure failure: a row of the table that no statistic may use."""
    return pd.DataFrame([{"task_id": task, "seed": 99, "success": False, "scored": False, **columns}])


def table(*parts: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(parts, ignore_index=True)


def two_arms(a: dict[str, list[int]], b: dict[str, list[int]]) -> pd.DataFrame:
    return table(arm(a, system="a"), arm(b, system="b"))


def simulated(n_tasks: int, n_seeds: int, alpha: float, beta: float, seed: int, **columns) -> pd.DataFrame:
    """Tasks whose pass probabilities are drawn from Beta(alpha, beta), each run ``n_seeds`` times."""
    rng = np.random.default_rng(seed)
    probabilities = rng.beta(alpha, beta, n_tasks)
    outcomes = {f"task{i:05d}": rng.binomial(1, p, n_seeds).tolist() for i, p in enumerate(probabilities)}
    return arm(outcomes, **columns)


def by_key(frame: pd.DataFrame, key: str) -> dict:
    """{group: {column: value}} of a result table with one ``by`` column."""
    return frame.set_index(key).to_dict("index")


# ---- pass_rate and grouping --------------------------------------------------------------------------------


def test_pass_rate_of_a_three_task_table_worked_by_hand():
    trials = table(
        arm(UNEVEN, system="x"),
        arm({"t1": [0], "t2": [1]}, system="y"),
        unscored("t3", system="x"),
        unscored("t1", system="z"),
    )
    out = stats.pass_rate(trials, ["system"])
    assert list(out.columns) == ["system", "n_trials", "n_tasks", "n_pass", "pass_rate", "task_macro"]
    x = {"n_trials": 6, "n_tasks": 3, "n_pass": 4, "pass_rate": 4 / 6, "task_macro": (1 + 1 / 2 + 0) / 3}
    y = {"n_trials": 2, "n_tasks": 2, "n_pass": 1, "pass_rate": 1 / 2, "task_macro": (0 + 1) / 2}
    assert by_key(out, "system") == {"x": pytest.approx(x), "y": pytest.approx(y)}  # z has no scored trial


def test_groups_keep_missing_keys_and_an_empty_by_means_one_group():
    trials = table(
        arm({"t1": [1], "t2": [0]}, endpoint_id="e1", effort="high"),
        arm({"t1": [1]}, endpoint_id="e1", effort=None),
        arm({"t1": [0]}, endpoint_id=None, effort=None),
    )
    out = stats.pass_rate(trials, ["endpoint_id", "effort"])
    assert out["n_trials"].tolist() == [2, 1, 1]
    assert out["endpoint_id"].isna().tolist() == [False, False, True]
    assert out["effort"].isna().tolist() == [False, True, True]
    whole = stats.pass_rate(trials, [])
    assert list(whole.columns) == ["n_trials", "n_tasks", "n_pass", "pass_rate", "task_macro"]
    assert whole.iloc[0].tolist() == pytest.approx([4, 2, 2, 2 / 4, (2 / 3 + 0) / 2])


def test_by_may_name_the_task_column():
    out = stats.pass_rate(arm(UNEVEN), ["task_id"])
    assert out["task_id"].tolist() == ["t1", "t2", "t3"]
    assert out["pass_rate"].tolist() == [1.0, 0.5, 0.0] and out["n_tasks"].tolist() == [1, 1, 1]


@pytest.mark.parametrize(
    "function", [stats.pass_rate, stats.bootstrap_ci, stats.variance_decomposition, stats.cost_per_success]
)
def test_a_table_without_scored_trials_gives_an_empty_result(function):
    trials = unscored("t1", system="x", cost_usd=1.0)
    for by in (["system"], []):
        out = function(trials, by)
        assert out.empty and list(out.columns)[: len(by)] == by and len(out.columns) > len(by)


# ---- bootstrap_ci ------------------------------------------------------------------------------------------


def test_bootstrap_reports_the_task_macro_rate_and_the_group_sizes():
    trials = table(arm(UNEVEN, system="x"), unscored("t3", system="x"))
    out = stats.bootstrap_ci(trials, ["system"], n_boot=2000)
    assert list(out.columns) == ["system", "estimate", "lo", "hi", "n_tasks", "n_trials", "interval"]
    row = out.iloc[0]
    assert row.estimate == pytest.approx(1 / 2)  # the mean of the task rates, not 4/6 of the trials
    assert (row.n_tasks, row.n_trials) == (3, 6)
    assert 0 <= row.lo <= row.estimate <= row.hi <= 1


# Exact resampling distributions, worked by hand. Each asked quantile lies well inside a step of the
# distribution function, so 10,000 resamples must reproduce it exactly.
def wilson_by_hand(passes: float, n: int, alpha: float) -> tuple[float, float]:
    z = NormalDist().inv_cdf(1 - alpha / 2)
    p = passes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


# The cluster bootstrap draws tasks and averages their observed rates. With few tasks the resampled mean takes
# few values whose chances are known exactly, so 10,000 resamples must reproduce the quantiles.
EXACT_INTERVALS = [
    # Task rates 1/2 and 0: the mean of two drawn tasks is 0, 1/4, 1/2 with chance 1/4, 1/2, 1/4. (Redrawing the
    # trials as well, as the earlier two-stage design did, could also give 3/4.)
    ({"t1": [1, 0], "t2": [0, 0]}, 0.05, 0, 1 / 2),
    ({"t1": [1, 0], "t2": [0, 0]}, 0.60, 1 / 4, 1 / 4),
    # Task rates 1, 1/2, 0 (two trials each): the mean of three draws is 0, 1/6, ..., 1 with cumulative chances
    # 1/27, 4/27, 10/27, 17/27, 23/27, 26/27, 1, so its 10% and 90% quantiles are 1/6 and 5/6.
    ({"t1": [1, 1], "t2": [1, 0], "t3": [0, 0]}, 0.20, 1 / 6, 5 / 6),
]


def widened(estimate: float, lo: float, hi: float, n_tasks: int) -> tuple[float, float]:
    scale = math.sqrt(n_tasks / (n_tasks - 1))
    return max(0.0, estimate - scale * (estimate - lo)), min(1.0, estimate + scale * (hi - estimate))


@pytest.mark.parametrize(("outcomes", "alpha", "lo", "hi"), EXACT_INTERVALS)
def test_bootstrap_interval_matches_the_exact_resampling_distribution(outcomes, alpha, lo, hi):
    # The quantiles of the exact distribution, stretched around the estimate by sqrt(T / (T - 1)).
    row = stats.bootstrap_ci(arm(outcomes), [], alpha=alpha).iloc[0]
    assert (row.lo, row.hi) == pytest.approx(widened(row.estimate, lo, hi, len(outcomes)))
    assert row.interval == "bootstrap"


@pytest.mark.parametrize("alpha", [0.05, 0.2])
def test_one_trial_per_task_gets_wilsons_interval(alpha):
    # A percentile bootstrap of a 0/1 mean under-covers on small task sets (E4: about 92% at 20 tasks).
    row = stats.bootstrap_ci(arm({"t1": [1], "t2": [1], "t3": [0]}), [], alpha=alpha).iloc[0]
    assert row.interval == "wilson" and (row.lo, row.hi) == pytest.approx(wilson_by_hand(2, 3, alpha))


def test_an_interval_never_has_zero_width():
    # Every task passes every trial: a bootstrap would say [1, 1]; Wilson's interval for 20 of 20 tasks does not.
    row = stats.bootstrap_ci(arm({f"t{i}": [1, 1] for i in range(20)}), []).iloc[0]
    assert row.interval == "wilson" and row.hi == 1 and row.lo == pytest.approx(wilson_by_hand(20, 20, 0.05)[0])
    assert 0.8 < row.lo < 0.9


def test_bootstrap_spread_matches_the_variance_of_the_task_mean():
    # Drawing tasks with replacement: the mean of n_tasks draws has variance var(task rates) / n_tasks.
    trials = simulated(1000, 2, 1.0, 1.0, seed=5)
    rates = trials.groupby("task_id")["success"].mean().to_numpy()
    sd = math.sqrt(rates.var(ddof=1) / len(rates))  # the bootstrap spread, with the sqrt(T / (T - 1)) correction
    row = stats.bootstrap_ci(trials, [], n_boot=4000).iloc[0]  # 4 million cells: drawn in several blocks
    assert row.hi - row.lo == pytest.approx(2 * 1.96 * sd, rel=0.05)
    assert (row.lo + row.hi) / 2 == pytest.approx(row.estimate, abs=sd / 4)


def test_bootstrap_is_reproducible_and_depends_only_on_the_groups_own_trials():
    x, y = simulated(40, 3, 0.5, 0.5, seed=1, system="x"), simulated(25, 2, 2.0, 1.0, seed=2, system="y")
    trials = table(x, y)
    first = stats.bootstrap_ci(trials, ["system"], n_boot=2000, seed=7)
    pd.testing.assert_frame_equal(first, stats.bootstrap_ci(trials, ["system"], n_boot=2000, seed=7))
    # neither the order of the rows nor their index labels matter
    shuffled = pd.concat([trials.sample(frac=1, random_state=0), unscored("task00000", system="x")])
    assert shuffled.index.has_duplicates
    pd.testing.assert_frame_equal(first, stats.bootstrap_ci(shuffled, ["system"], n_boot=2000, seed=7))
    # nor does the presence of other groups
    alone = stats.bootstrap_ci(y, ["system"], n_boot=2000, seed=7)
    pd.testing.assert_frame_equal(first.iloc[[1]].reset_index(drop=True), alone)


def test_bootstrap_can_cluster_on_another_column():
    # t1 and t2 are variants of one task family; families f1, f2, f3 have pass rates 1, 0, 0.
    trials = arm({"t1": [1], "t2": [1], "t3": [0], "t4": [0]})
    trials["family"] = trials["task_id"].map({"t1": "f1", "t2": "f1", "t3": "f2", "t4": "f3"})
    row = stats.bootstrap_ci(trials, [], cluster="family", n_boot=500).iloc[0]
    assert (row.n_tasks, row.n_trials) == (3, 4) and row.estimate == pytest.approx((1 + 0 + 0) / 3)
    assert stats.bootstrap_ci(trials, [], n_boot=500).iloc[0].estimate == pytest.approx(2 / 4)


def test_bootstrap_interval_covers_the_true_rate_in_most_simulated_tables():
    # 200 benchmarks of 40 tasks x 3 repeats; pass probabilities from Beta(0.5, 1), so the true rate is 1/3.
    truth = 0.5 / (0.5 + 1.0)
    trials = table(*(simulated(40, 3, 0.5, 1.0, seed=1000 + sim, sim=sim) for sim in range(200)))
    out = stats.bootstrap_ci(trials, ["sim"], n_boot=1000)
    covered = ((out["lo"] <= truth) & (truth <= out["hi"])).mean()
    assert len(out) == 200
    assert covered >= 0.90  # a 95% interval, on the wide side by design
    assert 0.15 < (out["hi"] - out["lo"]).mean() < 0.30  # and still informative: about +-0.12 around the rate


def test_ten_thousand_resamples_of_a_90_task_5_seed_table_are_fast():
    trials = simulated(90, 5, 0.5, 0.5, seed=3, system="x")
    start = time.perf_counter()
    stats.bootstrap_ci(trials, ["system"], n_boot=10_000)
    # About 0.05 s on a laptop; the bound only catches a rewrite that loses the vectorisation.
    assert time.perf_counter() - start < 3.0


def test_bootstrap_rejects_impossible_settings():
    with pytest.raises(ValueError, match="alpha"):
        stats.bootstrap_ci(arm(EVEN), [], alpha=1.0)
    with pytest.raises(ValueError, match="n_boot"):
        stats.bootstrap_ci(arm(EVEN), [], n_boot=0)


# ---- paired_bootstrap --------------------------------------------------------------------------------------


def test_paired_bootstrap_matches_the_exact_distribution_of_a_two_task_table():
    # The per-task differences are 1 and 0, so the mean of two drawn tasks is 0, 1/2, 1 with chance
    # 1/4, 1/2, 1/4; the 95% quantiles 0 and 1, stretched by sqrt(2/1) around 1/2, give [1/2 - sqrt(2)/2, 1]
    # (capped at 1). The sign-flip test sees one task that differs: either sign is as likely, so p = 1.
    result = stats.paired_bootstrap(two_arms({"t1": [1], "t2": [0]}, {"t1": [0], "t2": [0]}), A, B)
    assert (result.diff, result.hi, result.n_tasks) == (0.5, 1.0, 2)
    assert result.lo == pytest.approx(0.5 - math.sqrt(2) / 2)
    assert result.p_value == 1.0 and result.detail["p_method"] == "sign_flip_exact"
    assert result.method == "paired_bootstrap"


def test_paired_bootstrap_does_not_redraw_the_trials_within_a_task():
    # One task: a passes 1 of 2, b never. Its observed difference already carries the seed noise.
    result = stats.paired_bootstrap(two_arms({"t1": [1, 0]}, {"t1": [0, 0]}), A, B)
    assert (result.diff, result.lo, result.hi, result.n_tasks) == (0.5, 0.5, 0.5, 1)
    assert result.p_value == 1.0


def test_with_one_trial_per_task_the_paired_p_value_is_the_exact_mcnemar_test():
    # 20 tasks; a alone solves 4 of them, the other 16 agree. E4 found the earlier bootstrap p-value 0.02 here.
    a = {f"t{i:02d}": [int(i < 4 or (i >= 4 and i % 2 == 1))] for i in range(20)}
    b = {f"t{i:02d}": [int(i >= 4 and i % 2 == 1)] for i in range(20)}
    trials = two_arms(a, b)
    result = stats.paired_bootstrap(trials, A, B)
    assert result.p_value == pytest.approx(2 * 0.5 ** 4) == stats.mcnemar(trials, A, B).p_value
    assert result.detail["tasks_differing"] == 4


def test_paired_comparisons_use_only_tasks_scored_in_both_arms():
    high, low = {"endpoint_id": "x", "effort": "high"}, {"endpoint_id": "x", "effort": "low"}
    trials = table(
        arm({"t1": [1, 1], "t2": [1, 0], "only_high": [1, 1]}, **high),
        arm({"t1": [0, 0], "t2": [1, 0], "only_low": [1, 1]}, **low),
        arm({"t1": [1, 1], "t2": [1, 1]}, endpoint_id="y", effort="low"),  # another system: in neither arm
        unscored("t3", **high),
        unscored("t3", **low),
    )
    result = stats.paired_bootstrap(trials, high, low, n_boot=500)
    assert result.n_tasks == 2
    assert result.diff == pytest.approx((1 + 1 / 2) / 2 - (0 + 1 / 2) / 2)
    assert result.lo <= result.diff <= result.hi
    expected = {"rate_a": 0.75, "rate_b": 0.25, "n_trials_a": 4, "n_trials_b": 4, "tasks_only_a": 1,
                "tasks_only_b": 1}
    assert expected.items() <= result.detail.items()
    majority = stats.mcnemar(trials, high, low)
    assert majority.n_tasks == 2 and majority.detail["tasks_only_a"] == majority.detail["tasks_only_b"] == 1


def test_paired_bootstrap_p_value_is_smallest_for_a_clean_sweep_and_large_for_equal_arms():
    tasks = [f"t{i}" for i in range(8)]
    always, never = {task: [1, 1] for task in tasks}, {task: [0, 0] for task in tasks}
    sweep = stats.paired_bootstrap(two_arms(always, never), A, B, n_boot=999)
    assert (sweep.diff, sweep.lo, sweep.hi) == (1.0, 1.0, 1.0)
    assert sweep.p_value == pytest.approx(2 / 2 ** 8)  # exact: all 8 differences the same sign
    mixed = {task: [1, 0, i % 2] for i, task in enumerate(tasks)}
    equal = stats.paired_bootstrap(two_arms(mixed, mixed), A, B, n_boot=999)
    assert equal.diff == 0 and equal.lo == equal.hi == 0 and equal.p_value == 1.0
    single = {task: [i % 2] for i, task in enumerate(tasks)}  # one trial each: every resampled difference 0
    assert stats.paired_bootstrap(two_arms(single, single), A, B, n_boot=999).p_value == 1.0


def test_swapping_the_arms_flips_the_sign_of_a_paired_comparison():
    outcomes_a = {f"t{i}": [int(i % 3 > 0)] for i in range(12)}  # passes 8 of 12
    outcomes_b = {f"t{i}": [int(i % 4 == 0)] for i in range(12)}  # passes 3 of 12
    trials = two_arms(outcomes_a, outcomes_b)
    ab, ba = (stats.paired_bootstrap(trials, x, y, n_boot=2000, seed=3) for x, y in ((A, B), (B, A)))
    assert ab.diff == pytest.approx(8 / 12 - 3 / 12) and ba.diff == pytest.approx(-ab.diff)
    assert (ba.lo, ba.hi) == pytest.approx((-ab.hi, -ab.lo)) and ba.p_value == ab.p_value
    majority_ab, majority_ba = stats.mcnemar(trials, A, B), stats.mcnemar(trials, B, A)
    assert majority_ba.diff == -majority_ab.diff and majority_ba.p_value == majority_ab.p_value


def test_paired_bootstrap_is_reproducible_and_the_seed_drives_the_resampling():
    a, b = simulated(30, 3, 1.0, 1.0, seed=1, system="a"), simulated(30, 3, 1.0, 1.0, seed=2, system="b")
    trials = table(a, b)
    runs = [stats.paired_bootstrap(trials, A, B, n_boot=2000, seed=seed) for seed in (5, 5, 6, 7)]
    assert runs[0] == runs[1]
    assert len({run.p_value for run in runs}) > 1


def test_arm_selectors_match_missing_values_and_nullable_columns():
    trials = table(arm({"t1": [1, 0], "t2": [1, 0]}, model="m", effort=None),
                   arm({"t1": [0, 0], "t2": [1, 1]}, model="m", effort="high"))
    trials["seed"] = trials["seed"].astype("Int64")
    trials.loc[trials.index[-1], "seed"] = pd.NA  # like a job without a seed label
    no_effort = stats.paired_bootstrap(trials, {"model": "m", "effort": None}, {"effort": "high"}, n_boot=200)
    assert no_effort.detail["rate_a"] == 0.5 and no_effort.detail["rate_b"] == 0.5
    seed_0, seed_1 = {"effort": None, "seed": 0}, {"effort": None, "seed": 1}
    first_against_second = stats.paired_bootstrap(trials, seed_0, seed_1, n_boot=200)
    assert (first_against_second.diff, first_against_second.n_tasks) == (1.0, 2)
    assert first_against_second.detail["n_trials_a"] == first_against_second.detail["n_trials_b"] == 2


@pytest.mark.parametrize("test", [stats.paired_bootstrap, stats.mcnemar])
def test_paired_comparisons_reject_empty_and_disjoint_arms(test):
    trials = table(arm({"t1": [1]}, system="a"), arm({"t2": [1]}, system="b"), unscored("t1", system="c"))
    with pytest.raises(ValueError, match="arm b has no scored trials"):
        test(trials, A, {"system": "c"})
    with pytest.raises(ValueError, match="arm a has no scored trials"):
        test(trials, {"system": "nobody"}, B)
    with pytest.raises(ValueError, match="share no task"):
        test(trials, A, B)


def test_paired_result_is_a_pydantic_model_that_survives_json():
    trials = two_arms(EVEN, {"t1": [0, 0], "t2": [1, 1], "t3": [0, 1]})
    for result in (stats.paired_bootstrap(trials, A, B, n_boot=300), stats.mcnemar(trials, A, B)):
        assert isinstance(result, BaseModel) and isinstance(result, stats.PairedResult)
        assert stats.PairedResult.model_validate_json(result.model_dump_json()) == result


# ---- mcnemar -----------------------------------------------------------------------------------------------


def test_mcnemar_on_task_majorities_worked_by_hand():
    a = {"t1": [1, 1, 1], "t2": [1, 1, 0], "t3": [1, 1, 0], "t4": [1, 0, 1], "t5": [0, 0, 0], "t6": [0, 1, 0]}
    b = {"t1": [1, 1, 1], "t2": [0, 0, 0], "t3": [0, 0, 1], "t4": [0, 0, 0], "t5": [1, 1, 1], "t6": [0, 0, 0]}
    result = stats.mcnemar(two_arms(a, b), A, B)
    expected = {"a_pass_b_fail": 3, "a_fail_b_pass": 1, "both_pass": 1, "both_fail": 1, "ties_a": 0,
                "ties_b": 0}
    assert expected.items() <= result.detail.items()
    # 4 discordant tasks split 3 to 1: 2 * P(X <= 1) for X ~ Binomial(4, 1/2) = 2 * (1 + 4) / 16
    assert result.p_value == pytest.approx(0.625)
    assert result.diff == pytest.approx(4 / 6 - 2 / 6) and result.n_tasks == 6
    assert result.lo is None and result.hi is None and result.method == "mcnemar_exact"


def test_mcnemar_counts_a_tied_task_as_a_failure_and_reports_it():
    a = {"t1": [1, 0], "t2": [1, 1], "t3": [1, 0, 1, 0], "t4": [1]}
    b = {"t1": [1, 1], "t2": [1, 0], "t3": [0, 0, 0, 0], "t4": [1]}
    result = stats.mcnemar(two_arms(a, b), A, B)
    # a: tie, pass, tie, pass; b: pass, tie, fail, pass
    expected = {"ties_a": 2, "ties_b": 1, "a_pass_b_fail": 1, "a_fail_b_pass": 1, "both_pass": 1,
                "both_fail": 1}
    assert expected.items() <= result.detail.items()
    assert result.diff == 0 and result.p_value == 1.0


@pytest.mark.parametrize(("a_only", "b_only"), [(0, 0), (1, 0), (5, 0), (7, 2), (3, 12), (10, 10), (30, 14)])
def test_mcnemar_p_value_is_the_exact_binomial_test_on_discordant_tasks(a_only, b_only):
    # a_only tasks that only arm a solves, b_only that only arm b solves, 4 that both and 3 that neither solve
    solved = [(1, 0)] * a_only + [(0, 1)] * b_only + [(1, 1)] * 4 + [(0, 0)] * 3
    outcomes_a = {f"t{i}": [by_a] * 3 for i, (by_a, _) in enumerate(solved)}
    outcomes_b = {f"t{i}": [by_b] * 3 for i, (_, by_b) in enumerate(solved)}
    result = stats.mcnemar(two_arms(outcomes_a, outcomes_b), A, B)
    assert (result.detail["a_pass_b_fail"], result.detail["a_fail_b_pass"]) == (a_only, b_only)
    reference = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    assert result.p_value == pytest.approx(reference, rel=1e-12)
    assert result.diff == pytest.approx((a_only - b_only) / len(solved))


# ---- variance_decomposition --------------------------------------------------------------------------------

VARIANCE_COLUMNS = ["n_tasks", "n_trials", "var_task", "var_seed", "var_total", "icc", "n_tasks_repeated",
                    "share_disagree"]


def test_variance_decomposition_of_a_balanced_three_task_table_worked_by_hand():
    # Task rates 1, 1/2, 0 around 1/2, two trials each:
    #   MS_between = 2 * (1/4 + 0 + 1/4) / (3 - 1) = 1/2,  MS_within = (0 + 1/2 + 0) / (6 - 3) = 1/6
    #   var_task = (1/2 - 1/6) / 2 = 1/6,  var_seed = 1/6
    out = stats.variance_decomposition(arm(EVEN), [])
    assert list(out.columns) == VARIANCE_COLUMNS
    expected = [3, 6, 1 / 6, 1 / 6, 1 / 3, 1 / 2, 3, 1 / 3]
    assert out.iloc[0].to_dict() == pytest.approx(dict(zip(VARIANCE_COLUMNS, expected)))


def test_variance_decomposition_allows_unequal_numbers_of_trials():
    # 3, 2 and 1 trials with rates 1, 1/2, 0 around 4/6:
    #   SS_between = 3/9 + 2/36 + 4/9 = 5/6, MS_between = 5/12;  MS_within = (1/2) / (6 - 3) = 1/6
    #   n0 = (6 - (9 + 4 + 1) / 6) / 2 = 11/6;  var_task = (5/12 - 1/6) / (11/6) = 3/22
    # t3 has one trial, so only t1 and t2 can disagree, and t2 does.
    trials = table(arm(UNEVEN, system="x"), unscored("t3", system="x"))
    row = stats.variance_decomposition(trials, ["system"]).iloc[0]
    expected = [3, 6, 3 / 22, 1 / 6, 3 / 22 + 1 / 6, 9 / 20, 2, 1 / 2]
    assert row.drop("system").to_dict() == pytest.approx(dict(zip(VARIANCE_COLUMNS, expected)))


def test_variance_decomposition_with_one_trial_per_task_reports_only_the_total():
    row = stats.variance_decomposition(arm({"t1": [1], "t2": [1], "t3": [0], "t4": [0]}), []).iloc[0]
    assert all(math.isnan(row[column]) for column in ("var_task", "var_seed", "icc", "share_disagree"))
    assert row.var_total == pytest.approx(1 / 3)  # the sample variance of 1, 1, 0, 0
    assert (row.n_tasks, row.n_trials, row.n_tasks_repeated) == (4, 4, 0)


def test_variance_decomposition_at_the_extremes():
    # Repeats always agree: all the variance lies between tasks.
    agree = stats.variance_decomposition(arm({"t1": [1, 1], "t2": [0, 0], "t3": [1, 1]}), []).iloc[0]
    assert (agree.var_seed, agree.icc, agree.share_disagree) == (0, 1, 0)
    assert agree.var_task == pytest.approx(1 / 3)  # the sample variance of the rates 1, 0, 1
    # Every task passes once and fails once: tasks differ less than chance would make them, reported as 0.
    flips = stats.variance_decomposition(arm({"t1": [1, 0], "t2": [0, 1], "t3": [1, 0]}), []).iloc[0]
    assert (flips.var_task, flips.icc, flips.share_disagree) == (0, 0, 1)
    assert flips.var_seed == pytest.approx(1 / 2)
    # All trials pass: no variance, so no share to report.
    same = stats.variance_decomposition(arm({"t1": [1, 1], "t2": [1, 1]}), []).iloc[0]
    assert (same.var_task, same.var_seed, same.var_total) == (0, 0, 0) and math.isnan(same.icc)
    # A single task: its repeats give the within part, and there is no between part.
    single = stats.variance_decomposition(arm({"t1": [1, 0, 0]}), []).iloc[0]
    assert single.var_seed == pytest.approx(1 / 3) and math.isnan(single.var_task) and math.isnan(single.icc)


def test_variance_decomposition_recovers_simulated_components():
    # Pass probabilities from Beta(2, 2): their variance is 1/20 and the mean of p (1 - p) is 1/5.
    row = stats.variance_decomposition(simulated(4000, 4, 2.0, 2.0, seed=11), []).iloc[0]
    assert row.var_task == pytest.approx(0.05, abs=0.008)
    assert row.var_seed == pytest.approx(0.20, abs=0.008)
    assert row.icc == pytest.approx(0.20, abs=0.03)


# ---- holm --------------------------------------------------------------------------------------------------


def test_holm_on_the_textbook_four_hypothesis_example():
    # Sorted 0.005, 0.01, 0.03, 0.04 times 4, 3, 2, 1 gives 0.02, 0.03, 0.06, 0.04; made non-decreasing:
    # 0.02, 0.03, 0.06, 0.06. Same as R's p.adjust(c(0.01, 0.04, 0.03, 0.005), "holm").
    adjusted = stats.holm([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert isinstance(adjusted, list) and all(isinstance(p, float) for p in adjusted)


def test_holm_caps_at_one_keeps_the_input_order_and_handles_ties_and_trivial_input():
    assert stats.holm([0.5, 0.6, 0.9]) == [1.0, 1.0, 1.0]
    assert stats.holm([0.03, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert stats.holm([0.01, 0.01, 0.5]) == pytest.approx([0.03, 0.03, 0.5])
    assert stats.holm((0.2,)) == [0.2]
    assert stats.holm([]) == []


@pytest.mark.parametrize("bad", [[0.2, 1.5], [-0.1], [0.2, float("nan")]])
def test_holm_rejects_values_that_are_not_p_values(bad):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        stats.holm(bad)


# ---- cost_per_success --------------------------------------------------------------------------------------

COST_COLUMNS = ["n_trials", "n_missing_cost", "n_pass", "total_cost", "cost_per_success", "mean_cost",
                "mean_cost_pass", "mean_cost_fail"]


def costed(rows: list[tuple[str, int, float | None, str]], **columns) -> pd.DataFrame:
    """Scored trials given as (task, 0/1 outcome, cost in USD, cost source)."""
    return pd.DataFrame([{"task_id": task, "success": bool(outcome), "scored": True, "cost_usd": cost,
                          "cost_source": source, **columns} for task, outcome, cost, source in rows])


def test_cost_per_success_worked_by_hand():
    # an infrastructure failure that still cost money: not scored, so not counted
    crash = costed([("t2", 0, 9.00, "litellm")], system="x").assign(scored=False)
    trials = table(
        costed([("t1", 1, 0.10, "litellm"), ("t1", 1, 0.30, "litellm"), ("t2", 0, 0.60, "registry"),
                ("t3", 0, 1.00, "litellm")], system="x"),
        costed([("t1", 0, 0.50, "litellm")], system="y"),
        crash,
    )
    out = stats.cost_per_success(trials, ["system"])
    assert list(out.columns) == ["system", *COST_COLUMNS]
    got = by_key(out, "system")
    x = [4, 0, 2, 2.00, 2.00 / 2, 2.00 / 4, (0.10 + 0.30) / 2, (0.60 + 1.00) / 2]
    assert got["x"] == pytest.approx(dict(zip(COST_COLUMNS, x)))
    y = [1, 0, 0, 0.50, math.inf, 0.50, math.nan, 0.50]  # nothing passed: a success costs infinitely much
    assert got["y"] == pytest.approx(dict(zip(COST_COLUMNS, y)), nan_ok=True)


def test_cost_per_success_leaves_out_trials_whose_cost_is_unknown():
    trials = costed([("t1", 1, 0.20, "registry"), ("t2", 1, None, "none"), ("t3", 1, 0.0, "none"),
                     ("t4", 0, 0.40, "litellm")])
    row = stats.cost_per_success(trials, []).iloc[0]
    assert (row.n_trials, row.n_missing_cost, row.n_pass) == (2, 2, 1)  # a zero nobody priced is not a price
    assert row.total_cost == pytest.approx(0.60) and row.cost_per_success == pytest.approx(0.60)
    # No known cost at all (the oracle agent, for one): unknown, not free.
    unknown = stats.cost_per_success(trials[trials["cost_source"] == "none"], []).iloc[0]
    assert (unknown.n_trials, unknown.n_missing_cost, unknown.n_pass) == (0, 2, 0)
    assert all(math.isnan(unknown[column]) for column in ("total_cost", "cost_per_success", "mean_cost"))
    # A table without the cost_source column: a cost that is present is taken as known.
    bare = stats.cost_per_success(trials.drop(columns="cost_source"), []).iloc[0]
    assert (bare.n_trials, bare.n_missing_cost, bare.n_pass) == (3, 1, 2)


# ---- on the real table layout ------------------------------------------------------------------------------


def record(endpoint: str | None, task: str, seed: int, outcome: str,
           cost: float | None = None) -> TrialRecord:
    """A trial as the collector would record it; ``outcome`` is pass, fail, infra or running."""
    return TrialRecord(
        trial_id=f"{endpoint}/{task}/{seed}", benchmark="demo-bench", task_id=f"demo-bench/{task}",
        agent="terminus-2", endpoint_id=endpoint, seed=seed, outcome=outcome,
        scored=outcome in ("pass", "fail"), success=outcome == "pass", infra_failure=outcome == "infra",
        cost_usd=cost, cost_source="none" if cost is None else "litellm",
    )


def test_statistics_run_on_a_table_stored_by_the_collector(tmp_path):
    lab, host = "lab/model-a", "host/model-a"
    records = [
        record(lab, "t1", 1, "pass", 0.10), record(lab, "t1", 2, "pass", 0.10),
        record(lab, "t2", 1, "pass", 0.10), record(lab, "t2", 2, "fail", 0.10),
        record(lab, "t3", 1, "fail", 0.10), record(lab, "t3", 2, "fail", 0.10),
        record(lab, "t3", 3, "infra", 5.00), record(lab, "t1", 3, "running"),
        record(host, "t1", 1, "pass", 0.02), record(host, "t1", 2, "fail", 0.02),
        record(host, "t2", 1, "fail", 0.02), record(host, "t2", 2, "fail", 0.02),
        record(host, "t3", 1, "fail", 0.02), record(host, "t3", 2, "infra", 0.02),
        record(None, "t1", 1, "pass"),  # e.g. an oracle run: no endpoint, no cost
    ]
    trials = read_parquet(write_parquet(to_frame(records), tmp_path / "trials.parquet"))
    by, a, b = ["endpoint_id"], {"endpoint_id": lab}, {"endpoint_id": host}

    rates = stats.pass_rate(trials, by)  # groups in key order: host, lab, missing endpoint
    assert rates["endpoint_id"].isna().tolist() == [False, False, True]
    assert rates["n_trials"].tolist() == [5, 6, 1] and rates["n_pass"].tolist() == [1, 3, 1]
    assert rates["task_macro"].tolist() == pytest.approx([(1 / 2 + 0 + 0) / 3, (1 + 1 / 2 + 0) / 3, 1])

    intervals = stats.bootstrap_ci(trials, by, n_boot=500)
    assert intervals["estimate"].tolist() == pytest.approx(rates["task_macro"].tolist())
    assert stats.variance_decomposition(trials, by)["n_tasks_repeated"].tolist() == [2, 3, 0]

    costs = stats.cost_per_success(trials, by)
    assert costs["total_cost"].tolist() == pytest.approx([0.10, 0.60, math.nan], nan_ok=True)
    assert costs["cost_per_success"].tolist() == pytest.approx([0.10, 0.20, math.nan], nan_ok=True)
    assert costs["n_missing_cost"].tolist() == [0, 0, 1]

    paired = stats.paired_bootstrap(trials, a, b, n_boot=500)
    assert paired.n_tasks == 3 and paired.diff == pytest.approx(1 / 2 - 1 / 6)
    majority = stats.mcnemar(trials, a, b)  # lab: pass, tie, fail; host: tie, fail, fail
    expected = {"a_pass_b_fail": 1, "a_fail_b_pass": 0, "ties_a": 1, "ties_b": 1}
    assert expected.items() <= majority.detail.items()
    assert majority.p_value == 1.0
