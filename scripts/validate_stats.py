"""Validation by construction: do ScoreReceipt's intervals and tests behave as advertised on simulated
agent-benchmark tables whose truth is known? (Results: docs/statistics.md.)

    python scripts/validate_stats.py [--workers 3] [-o stats_validation]

The code under test is ``scorereceipt.stats``; it is only called, never changed. Every simulated table has the
layout of the real trial table (one row per scored attempt: ``task_id``, ``seed``, ``success``, ``scored``, and
``model`` for the arm), and every statistic comes from the module's public functions.

Simulation model. Tasks are a random sample from a population of tasks: each replication draws a fresh set of T
tasks whose true solve probabilities p_t come from a Beta(a, b) distribution, then runs every task n times (n
"seeds", independent repeats), each attempt passing with probability p_t. Two estimands are checked in the same
replications:

* population: E[p] = a / (a + b), the pass rate on a new task drawn from the same population. This is what a
  bootstrap that resamples tasks targets, and the headline numbers are about it.
* fixed set: mean(p_t) over the T tasks actually drawn, the right target when a claim is only about these tasks
  (e.g. "on Terminal-Bench's 89 tasks"). Its coverage is averaged over task sets.

Coverage is scored for a continuous truth. The estimate lives on a grid (multiples of 1/(n T) at most), and the
simulated population means 0.5 and 0.25 lie on that grid for some T, so a percentile endpoint can equal the truth
exactly: with 20 tasks and one seed that happens in about 8% of replications. A real benchmark's true rate is
never exactly on the grid, so an endpoint that equals the truth counts as half a hit (the average of the truth
an infinitesimal step to either side). The literal closed-interval coverage and the share of such ties are in the
CSV as well.

Experiments (all with one master seed, so a rerun gives the same numbers):

1. coverage of the 95% ``bootstrap_ci`` for T in {20, 40, 60, 89} x n in {1, 2, 3};
2. false-positive rate of ``paired_bootstrap`` and ``mcnemar`` at alpha = 0.05 when both arms have the same p_t,
   and power when arm B's per-task logit is shifted to raise the population pass rate by 5 or 10 points; a
   one-sample t-test on the per-task differences is computed alongside as a reference (not part of the toolkit);
3. recovery of the between-task and within-task (seed) variance by ``variance_decomposition``;
4. ``holm`` against statsmodels' ``multipletests`` on random p-values, and its family-wise error rate;
5. a check that the inner bootstrap size used here for speed (n_boot = 1,000; the toolkit default is 10,000)
   does not change the coverage.

Scenarios: Beta(0.4, 0.4) (U-shaped: many tasks near 0 or 1) and Beta(2, 2) (moderate), both with mean 0.5, as
in the brief; Beta(0.3, 0.9) (U-shaped with mean 0.25, a low pass rate) is added for experiments 1 and 3 only.

Outputs (in ``--out``): coverage.csv, paired_tests.csv, variance_decomposition.csv, holm.csv, nboot_check.csv,
summary.json, coverage.pdf and coverage.png. Monte Carlo standard errors of every rate are in the CSVs.
Offline: no network and no API calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import integrate, optimize, special
from scipy import stats as sps

from scorereceipt import stats

DEFAULT_OUT = Path("stats_validation")
MASTER_SEED = 20261118

TASK_COUNTS = (20, 40, 60, 89)  # Terminal-Bench 2.x has 89 tasks
SEED_COUNTS = (1, 2, 3)
GAINS = (0.0, 0.05, 0.10)  # population task-macro pass rate of arm B minus arm A
ALPHA = 0.05
Z = float(sps.norm.ppf(1 - ALPHA / 2))

# name -> (a, b, label, in the brief?)
SCENARIOS = {
    "u_shaped": (0.4, 0.4, "Beta(0.4, 0.4), U-shaped", True),
    "moderate": (2.0, 2.0, "Beta(2, 2), moderate", True),
    "low_u": (0.3, 0.9, "Beta(0.3, 0.9), U-shaped, mean 0.25", False),
}
SCENARIO_ID = {name: i for i, name in enumerate(SCENARIOS)}
PAIRED_SCENARIOS = ("u_shaped", "moderate")
NBOOT_CELLS = (("u_shaped", 20, 1), ("moderate", 89, 3))
ARM_A, ARM_B = {"model": "A"}, {"model": "B"}

EXPERIMENT_ID = {"coverage": 1, "paired": 2, "variance": 3, "nboot": 4, "holm": 5}


# ---- ground truth ------------------------------------------------------------------------------------------


def cell_rng(experiment: str, *key: int) -> np.random.Generator:
    """A generator for one simulation cell, fixed by the master seed and the cell's key (not by run order)."""
    return np.random.default_rng(np.random.SeedSequence(MASTER_SEED, spawn_key=(EXPERIMENT_ID[experiment], *key)))


def beta_truth(a: float, b: float) -> tuple[float, float, float]:
    """Mean of p, Var(p) (the between-task variance) and E[p(1-p)] (the within-task, seed variance)."""
    mean = a / (a + b)
    var_task = mean * (1 - mean) / (a + b + 1)
    return mean, var_task, mean * (1 - mean) - var_task


def beta_power_moment(a: float, b: float, n: int) -> float:
    """E[p^n] for p ~ Beta(a, b)."""
    return float(np.prod([(a + i) / (a + b + i) for i in range(n)]))


def shifted_mean(a: float, b: float, delta: float) -> float:
    """E[expit(logit(p) + delta)] for p ~ Beta(a, b), integrated on the logit scale (smooth, no endpoint poles)."""
    log_norm = special.betaln(a, b)

    def integrand(x: float) -> float:
        density = np.exp(a * special.log_expit(x) + b * special.log_expit(-x) - log_norm)  # density of logit(p)
        return special.expit(x + delta) * density

    value, _ = integrate.quad(integrand, -np.inf, np.inf, limit=500, epsabs=1e-13, epsrel=1e-12)
    return float(value)


def logit_shift(a: float, b: float, gain: float) -> float:
    """The shift of every task's logit that raises the population pass rate by ``gain``."""
    if gain == 0:
        return 0.0
    mean = a / (a + b)
    return float(optimize.brentq(lambda d: shifted_mean(a, b, d) - mean - gain, 0.0, 20.0, xtol=1e-13))


def shift(p: np.ndarray, delta: float) -> np.ndarray:
    """expit(logit(p) + delta), written so that p = 0 and p = 1 stay put."""
    e = np.exp(delta)
    return p * e / (1.0 - p + p * e)


# ---- trial tables in the harness layout --------------------------------------------------------------------

_TASK_IDS: dict[int, np.ndarray] = {}


def task_ids(n_tasks: int) -> np.ndarray:
    if n_tasks not in _TASK_IDS:
        _TASK_IDS[n_tasks] = np.array([f"sim-bench/task{i:03d}" for i in range(n_tasks)], dtype=object)
    return _TASK_IDS[n_tasks]


def trial_table(*arms: tuple[str, np.ndarray]) -> pd.DataFrame:
    """Scored trials, one row per attempt, for arms given as (model name, (T, n) array of 0/1 outcomes)."""
    parts: dict[str, list[np.ndarray]] = {"task_id": [], "seed": [], "success": [], "model": []}
    for name, outcomes in arms:
        n_tasks, n_seeds = outcomes.shape
        parts["task_id"].append(np.repeat(task_ids(n_tasks), n_seeds))
        parts["seed"].append(np.tile(np.arange(1, n_seeds + 1), n_tasks))
        parts["success"].append(outcomes.reshape(-1).astype(bool))
        parts["model"].append(np.full(n_tasks * n_seeds, name, dtype=object))
    frame = pd.DataFrame({column: np.concatenate(values) for column, values in parts.items()})
    frame["scored"] = True
    return frame


def simulate(rng: np.random.Generator, a: float, b: float, reps: int, n_tasks: int,
             n_seeds: int) -> tuple[np.ndarray, np.ndarray]:
    """True probabilities (reps, T) and outcomes (reps, T, n) of ``reps`` independent benchmarks."""
    p = rng.beta(a, b, size=(reps, n_tasks))
    return p, rng.random((reps, n_tasks, n_seeds)) < p[:, :, None]


def share(hits: np.ndarray) -> tuple[float, float]:
    """A Monte Carlo proportion and its standard error."""
    m = float(np.mean(hits))
    return m, float(np.sqrt(m * (1 - m) / len(hits)))


def covers(lo: np.ndarray, hi: np.ndarray, truth) -> np.ndarray:
    """Per replication: 1 if the truth is strictly inside [lo, hi], 1/2 if it equals an endpoint, 0 otherwise.

    See the module docstring: an endpoint can equal a simulated truth that lies on the estimate's grid, which a
    real (continuous) true rate never does; half a hit is the coverage of a truth an infinitesimal step to either
    side.
    """
    inside = (lo < truth) & (truth < hi)
    at_end = (lo == truth) | (hi == truth)
    return np.where(inside, 1.0, np.where(at_end, 0.5, 0.0))


def mean_se(scores: np.ndarray) -> tuple[float, float]:
    """A Monte Carlo mean of per-replication scores and its standard error."""
    return float(np.mean(scores)), float(np.std(scores, ddof=1) / np.sqrt(len(scores)))


# ---- 1. coverage of bootstrap_ci ---------------------------------------------------------------------------


def coverage_cell(job: tuple) -> dict:
    scenario, n_tasks, n_seeds, reps, n_boot = job
    a, b, _, in_brief = SCENARIOS[scenario]
    mean, var_task, var_seed = beta_truth(a, b)
    rng = cell_rng("coverage", SCENARIO_ID[scenario], n_tasks, n_seeds)
    p, y = simulate(rng, a, b, reps, n_tasks, n_seeds)
    boot_seeds = rng.integers(0, 2**32 - 1, size=reps)  # every replication gets its own bootstrap stream
    est, lo, hi = np.empty(reps), np.empty(reps), np.empty(reps)
    for r in range(reps):
        out = stats.bootstrap_ci(trial_table(("A", y[r])), [], n_boot=n_boot, seed=int(boot_seeds[r]))
        est[r], lo[r], hi[r] = out.loc[0, ["estimate", "lo", "hi"]].to_numpy(dtype=float)
    assert np.allclose(est, y.mean(axis=2).mean(axis=1)), "estimate is not the task-macro pass rate"
    fixed = p.mean(axis=1)
    # Normal-theory guides. True sampling SD of the estimate around each estimand, and the SD the two-stage
    # bootstrap reproduces on average: the task stage gives (T-1)/T of the true variance, the trial stage adds
    # the seed variance again, E[p(1-p)] (n-1)/n^2 per task.
    sd_pop = np.sqrt((var_task + var_seed / n_seeds) / n_tasks)
    sd_fixed = np.sqrt(var_seed / (n_seeds * n_tasks))
    sd_boot = np.sqrt(((n_tasks - 1) / n_tasks * (var_task + var_seed / n_seeds)
                       + var_seed * (n_seeds - 1) / n_seeds**2) / n_tasks)
    cov_pop, se_pop = mean_se(covers(lo, hi, mean))
    cov_fixed, se_fixed = mean_se(covers(lo, hi, fixed))  # a continuous truth: never exactly an endpoint
    width = hi - lo
    return {
        "scenario": scenario, "a": a, "b": b, "in_brief": in_brief, "n_tasks": n_tasks, "n_seeds": n_seeds,
        "reps": reps, "n_boot": n_boot, "true_mean": mean,
        "coverage_pop": cov_pop, "mc_se_pop": se_pop,
        "coverage_pop_closed": float(np.mean((lo <= mean) & (mean <= hi))),
        "share_endpoint_at_truth_pop": float(np.mean((lo == mean) | (hi == mean))),
        "miss_below_pop": float(np.mean(hi < mean)), "miss_above_pop": float(np.mean(lo > mean)),
        "coverage_fixed": cov_fixed, "mc_se_fixed": se_fixed,
        "miss_below_fixed": float(np.mean(hi < fixed)), "miss_above_fixed": float(np.mean(lo > fixed)),
        "mean_width": float(width.mean()), "oracle_width_pop": 2 * Z * sd_pop,
        "width_ratio_pop": float(width.mean() / (2 * Z * sd_pop)),
        "oracle_width_fixed": 2 * Z * sd_fixed, "share_zero_width": float(np.mean(width == 0)),
        "sd_estimate_empirical": float(est.std(ddof=1)), "sd_estimate_theory": sd_pop,
        "mean_bias_estimate": float(est.mean() - mean),
        "predicted_coverage_pop": float(2 * sps.norm.cdf(Z * sd_boot / sd_pop) - 1),
        "predicted_coverage_fixed": float(2 * sps.norm.cdf(Z * sd_boot / sd_fixed) - 1),
    }


# ---- 2. false positives and power of paired_bootstrap and mcnemar --------------------------------------------


def paired_cell(job: tuple) -> dict:
    scenario, n_tasks, n_seeds, gain, delta, reps, n_boot = job
    a, b, _, _ = SCENARIOS[scenario]
    _, _, var_seed = beta_truth(a, b)
    rng = cell_rng("paired", SCENARIO_ID[scenario], n_tasks, n_seeds, round(gain * 100))
    p_a = rng.beta(a, b, size=(reps, n_tasks))
    p_b = shift(p_a, delta)  # the same tasks; B's logit raised by delta on every task (delta = 0: identical)
    y_a = rng.random((reps, n_tasks, n_seeds)) < p_a[:, :, None]
    y_b = rng.random((reps, n_tasks, n_seeds)) < p_b[:, :, None]  # arms run independently on each task
    boot_seeds = rng.integers(0, 2**32 - 1, size=reps)
    out = {k: np.empty(reps) for k in ("diff", "lo", "hi", "p_boot", "diff_majority", "p_mcnemar", "discordant",
                                       "ties")}
    for r in range(reps):
        trials = trial_table(("A", y_a[r]), ("B", y_b[r]))
        boot = stats.paired_bootstrap(trials, ARM_B, ARM_A, n_boot=n_boot, seed=int(boot_seeds[r]))  # B minus A
        test = stats.mcnemar(trials, ARM_B, ARM_A)
        out["diff"][r], out["lo"][r], out["hi"][r], out["p_boot"][r] = boot.diff, boot.lo, boot.hi, boot.p_value
        out["diff_majority"][r], out["p_mcnemar"][r] = test.diff, test.p_value
        out["discordant"][r] = test.detail["a_pass_b_fail"] + test.detail["a_fail_b_pass"]
        out["ties"][r] = test.detail["ties_a"] + test.detail["ties_b"]
    per_task = y_b.mean(axis=2) - y_a.mean(axis=2)  # (reps, T): per-task differences in pass rate
    assert np.allclose(out["diff"], per_task.mean(axis=1)), "diff is not the task-macro difference"
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_t = sps.ttest_1samp(per_task, 0.0, axis=1).pvalue
    p_t = np.where(np.isnan(p_t), 1.0, p_t)  # every difference zero: nothing to reject
    diff_t = per_task.mean(axis=1)
    true_fixed = (p_b - p_a).mean(axis=1)
    row = {"scenario": scenario, "a": a, "b": b, "n_tasks": n_tasks, "n_seeds": n_seeds, "true_gain_pop": gain,
           "delta_logit": delta, "reps": reps, "n_boot": n_boot,
           "mean_true_gain_fixed": float(true_fixed.mean())}
    for name, p_value, diff in (("boot", out["p_boot"], out["diff"]), ("mcnemar", out["p_mcnemar"],
                                                                        out["diff_majority"]),
                                ("ttest_ref", p_t, diff_t)):
        rejected = p_value <= ALPHA
        row[f"reject_{name}"], row[f"mc_se_{name}"] = share(rejected)
        row[f"reject_right_sign_{name}"] = float(np.mean(rejected & (diff > 0)))
        row[f"reject_wrong_sign_{name}"] = float(np.mean(rejected & (diff < 0)))
    if gain == 0:  # normal-theory guide to the bootstrap's false-positive rate (see coverage_cell)
        sd_true = np.sqrt(2 * var_seed / (n_seeds * n_tasks))
        sd_boot = np.sqrt(((n_tasks - 1) / n_tasks * 2 * var_seed / n_seeds
                           + 2 * var_seed * (n_seeds - 1) / n_seeds**2) / n_tasks)
        row["predicted_fpr_boot"] = float(2 * sps.norm.sf(Z * sd_boot / sd_true))
    else:
        row["predicted_fpr_boot"] = float("nan")
    # Interval coverage of the true gain. "No difference" is exactly 0 in reality too, so at gain 0 the closed
    # interval is scored (and equals 1 - the false-positive rate, up to the p-value's own tie rule); a real nonzero
    # gain is continuous, so there an endpoint equal to it counts as half (see covers).
    closed_pop = (out["lo"] <= gain) & (gain <= out["hi"])
    closed_fixed = (out["lo"] <= true_fixed) & (true_fixed <= out["hi"])
    row["ci_coverage_pop"], row["ci_mc_se_pop"] = mean_se(
        closed_pop.astype(float) if gain == 0 else covers(out["lo"], out["hi"], gain))
    row["ci_coverage_pop_closed"] = float(closed_pop.mean())
    row["ci_coverage_fixed"], _ = mean_se(
        closed_fixed.astype(float) if gain == 0 else covers(out["lo"], out["hi"], true_fixed))
    row.update({"mean_diff": float(out["diff"].mean()), "mean_ci_width": float((out["hi"] - out["lo"]).mean()),
                "mean_diff_majority": float(out["diff_majority"].mean()),
                "mean_discordant_tasks": float(out["discordant"].mean()),
                "mean_tied_tasks": float(out["ties"].mean())})
    return row


# ---- 3. variance decomposition -----------------------------------------------------------------------------


def variance_cell(job: tuple) -> list[dict]:
    scenario, n_tasks, n_seeds, reps = job
    a, b, _, in_brief = SCENARIOS[scenario]
    mean, var_task, var_seed = beta_truth(a, b)
    rng = cell_rng("variance", SCENARIO_ID[scenario], n_tasks, n_seeds)
    p, y = simulate(rng, a, b, reps, n_tasks, n_seeds)
    trials = pd.DataFrame({  # all replications in one table, one group per replication
        "sim": np.repeat(np.arange(reps), n_tasks * n_seeds),
        "task_id": np.tile(np.repeat(task_ids(n_tasks), n_seeds), reps),
        "seed": np.tile(np.arange(1, n_seeds + 1), reps * n_tasks),
        "success": y.reshape(-1), "scored": True})
    est = stats.variance_decomposition(trials, ["sim"]).set_index("sim").sort_index()
    assert len(est) == reps and (est["n_trials"] == n_tasks * n_seeds).all()
    disagree_pop = 1 - beta_power_moment(a, b, n_seeds) - beta_power_moment(b, a, n_seeds)
    fixed_task, fixed_seed = p.var(axis=1, ddof=1), (p * (1 - p)).mean(axis=1)
    truth = {  # component -> (population value, the drawn task set's own value per replication)
        "var_task": (var_task, fixed_task),
        "var_seed": (var_seed, fixed_seed),
        "var_total": (mean * (1 - mean), fixed_task + fixed_seed),
        "icc": (var_task / (mean * (1 - mean)), fixed_task / (fixed_task + fixed_seed)),
        "share_disagree": (disagree_pop, (1 - p**n_seeds - (1 - p)**n_seeds).mean(axis=1)),
    }
    rows = []
    for component, (pop, fixed) in truth.items():
        values = est[component].to_numpy(dtype=float)
        ok = ~np.isnan(values)
        row = {"scenario": scenario, "a": a, "b": b, "in_brief": in_brief, "n_tasks": n_tasks,
               "n_seeds": n_seeds, "reps": reps, "component": component, "n_estimable": int(ok.sum())}
        if ok.any():
            v = values[ok]
            row.update({"truth_pop": pop, "mean_estimate": float(v.mean()), "median_estimate": float(np.median(v)),
                        "sd_estimate": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                        "bias_pop": float(v.mean() - pop), "rel_bias_pop": float(v.mean() / pop - 1),
                        "rmse_pop": float(np.sqrt(np.mean((v - pop) ** 2))),
                        "mean_truth_fixed": float(fixed[ok].mean()),
                        "bias_fixed": float(np.mean(v - fixed[ok])),
                        "share_zero": float(np.mean(v == 0))})
        else:
            row["truth_pop"] = pop
        rows.append(row)
    return rows


# ---- 4. holm -----------------------------------------------------------------------------------------------


def holm_checks(families: int, null_families: int) -> list[dict]:
    from statsmodels.stats.multitest import multipletests

    rng = cell_rng("holm", 0)
    kinds = ("uniform", "mostly_small", "rounded_ties", "boundary_values")
    worst = {kind: 0.0 for kind in kinds}
    mismatched = {kind: 0 for kind in kinds}
    counted = {kind: 0 for kind in kinds}
    for i in range(families):
        kind = kinds[i % len(kinds)]
        m = int(rng.integers(1, 31))
        if kind == "uniform":
            p = rng.random(m)
        elif kind == "mostly_small":  # as when several effects are real
            p = rng.beta(0.3, 3.0, m)
        elif kind == "rounded_ties":
            p = np.round(rng.random(m), 2)
        else:  # exact ties, 0, 1 and products that land on alpha exactly
            p = rng.choice(np.array([0.0, 0.001, 0.0125, 0.025, 0.05, 0.5, 1.0]), m)
        ours = np.asarray(stats.holm(p.tolist()))
        reject, reference, _, _ = multipletests(p, alpha=ALPHA, method="holm")
        worst[kind] = max(worst[kind], float(np.max(np.abs(ours - reference))))
        mismatched[kind] += int(np.any((ours <= ALPHA) != reject))
        counted[kind] += 1
    rows = [{"check": f"vs_statsmodels_{kind}", "families": counted[kind], "max_abs_diff": worst[kind],
             "families_with_decision_mismatch": mismatched[kind]} for kind in kinds]
    for m in (2, 5, 10, 20):  # all nulls true, independent p-values: P(any rejection) = 1 - (1 - alpha/m)^m
        p = rng.random((null_families, m))
        any_rejected = np.array([min(stats.holm(row.tolist())) <= ALPHA for row in p])
        fwer, se = share(any_rejected)
        rows.append({"check": f"fwer_global_null_m{m}", "families": null_families, "fwer": fwer, "mc_se": se,
                     "fwer_expected": 1 - (1 - ALPHA / m) ** m})
    return rows


# ---- 5. inner bootstrap size -------------------------------------------------------------------------------


def nboot_cell(job: tuple) -> dict:
    scenario, n_tasks, n_seeds, reps, small, large = job
    a, b, _, _ = SCENARIOS[scenario]
    mean = a / (a + b)
    rng = cell_rng("nboot", SCENARIO_ID[scenario], n_tasks, n_seeds)
    _, y = simulate(rng, a, b, reps, n_tasks, n_seeds)
    seeds = rng.integers(0, 2**32 - 1, size=(reps, 2))
    ends = np.empty((reps, 2, 2))
    for r in range(reps):
        trials = trial_table(("A", y[r]))
        for j, n_boot in enumerate((small, large)):
            out = stats.bootstrap_ci(trials, [], n_boot=n_boot, seed=int(seeds[r, j]))
            ends[r, j] = out.loc[0, ["lo", "hi"]].to_numpy(dtype=float)
    covered = covers(ends[:, :, 0], ends[:, :, 1], mean)  # (reps, 2): 1, 1/2 or 0 per interval
    return {"scenario": scenario, "n_tasks": n_tasks, "n_seeds": n_seeds, "reps": reps,
            "n_boot_small": small, "n_boot_large": large,
            "coverage_small": float(covered[:, 0].mean()), "coverage_large": float(covered[:, 1].mean()),
            "share_decision_differs": float(np.mean(covered[:, 0] != covered[:, 1])),
            "mean_abs_diff_lo": float(np.mean(np.abs(ends[:, 0, 0] - ends[:, 1, 0]))),
            "mean_abs_diff_hi": float(np.mean(np.abs(ends[:, 0, 1] - ends[:, 1, 1]))),
            "mean_width_small": float(np.mean(ends[:, 0, 1] - ends[:, 0, 0])),
            "mean_width_large": float(np.mean(ends[:, 1, 1] - ends[:, 1, 0]))}


# ---- figure ------------------------------------------------------------------------------------------------

SEED_STYLE = {1: ("#0072B2", "o", "-"), 2: ("#D55E00", "s", "--"), 3: ("#009E73", "^", ":")}  # Okabe-Ito


def coverage_figure(coverage: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7, "axes.titlesize": 7,
                         "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    panels = [s for s in PAIRED_SCENARIOS]  # the two distributions of the brief
    shown = coverage[coverage["scenario"].isin(panels)]
    low = float((shown["coverage_pop"] - Z * shown["mc_se_pop"]).min())
    high = float((shown["coverage_pop"] + Z * shown["mc_se_pop"]).max())
    fig, axes = plt.subplots(1, 2, figsize=(3.03, 1.95), sharey=True)
    offsets = {1: -2.4, 2: 0.0, 3: 2.4}
    for ax, scenario in zip(axes, panels):
        ax.axhline(0.95, color="0.45", lw=0.9, zorder=1)  # solid grey: the series own the dash patterns
        for n_seeds, (color, marker, style) in SEED_STYLE.items():
            rows = shown[(shown["scenario"] == scenario) & (shown["n_seeds"] == n_seeds)].sort_values("n_tasks")
            ax.errorbar(rows["n_tasks"] + offsets[n_seeds], rows["coverage_pop"], yerr=Z * rows["mc_se_pop"],
                        color=color, marker=marker, ms=3.4, lw=1.0, ls=style, elinewidth=0.8, capsize=1.6,
                        capthick=0.8, label=f"{n_seeds} seed" + ("s" if n_seeds > 1 else ""), zorder=3)
        ax.set_title(SCENARIOS[scenario][2], pad=3)
        ax.set_xticks(TASK_COUNTS)
        ax.set_xlim(12, 97)
        ax.set_xlabel("tasks")
        ax.tick_params(length=2.5, pad=1.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    bottom, top = min(0.93, low - 0.004), max(0.985, high + 0.004)
    axes[0].set_ylim(bottom, top)
    ticks = [t / 100 for t in range(81, 101, 2) if bottom <= t / 100 <= top]  # odd percents: 95% gets a label
    axes[0].set_yticks(ticks)
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for ax in axes:  # light grid, except at 95%, where the reference line is
        for tick in ticks:
            if abs(tick - 0.95) > 1e-9:
                ax.axhline(tick, color="0.9", lw=0.5, zorder=0)
    axes[0].set_ylabel("coverage of the 95% interval")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.0),
               handlelength=2.2, columnspacing=1.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.9))
    fig.savefig(out / "coverage.pdf")
    fig.savefig(out / "coverage.png", dpi=300)
    plt.close(fig)


# ---- reporting ---------------------------------------------------------------------------------------------


def pct(x: float, se: float | None = None, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}" + ("" if se is None else f" ± {100 * se:.{digits}f}")


def markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def report(coverage: pd.DataFrame, paired: pd.DataFrame, variance: pd.DataFrame, holm: pd.DataFrame,
           nboot: pd.DataFrame) -> str:
    out = []
    cells = coverage.set_index(["scenario", "n_tasks", "n_seeds"])
    for estimand in ("pop", "fixed"):
        rows = [[SCENARIOS[s][2], str(t)] + [pct(cells.loc[(s, t, n), f"coverage_{estimand}"],
                                                 cells.loc[(s, t, n), f"mc_se_{estimand}"]) for n in SEED_COUNTS]
                for s in SCENARIOS for t in TASK_COUNTS]
        title = {"pop": "population mean E[p]", "fixed": "fixed-set mean of the drawn tasks"}[estimand]
        out.append(f"Coverage (%) of the 95% bootstrap_ci for the {title} (± 1 Monte Carlo SE; an endpoint equal "
                   "to the truth counts as half)\n")
        out.append(markdown(["scenario", "tasks", "1 seed", "2 seeds", "3 seeds"], rows) + "\n")
    rows = [[SCENARIOS[s][2], str(t)] + [f"{pct(cells.loc[(s, t, n), 'coverage_pop_closed'])} "
                                         f"({pct(cells.loc[(s, t, n), 'share_endpoint_at_truth_pop'])})"
                                         for n in SEED_COUNTS] for s in SCENARIOS for t in TASK_COUNTS]
    out.append("Literal closed-interval coverage (%) of the population mean, and (in brackets) % of replications "
               "with an endpoint exactly at the truth\n")
    out.append(markdown(["scenario", "tasks", "1 seed", "2 seeds", "3 seeds"], rows) + "\n")
    widths = [[SCENARIOS[s][2], str(t)] + [f"{cells.loc[(s, t, n), 'width_ratio_pop']:.2f}" for n in SEED_COUNTS]
              for s in SCENARIOS for t in (20, 89)]
    out.append("Mean interval width / oracle width (2 x 1.96 x true SD for the population mean)\n")
    out.append(markdown(["scenario", "tasks", "1 seed", "2 seeds", "3 seeds"], widths) + "\n")
    pc = paired.set_index(["scenario", "n_tasks", "n_seeds", "true_gain_pop"])
    for gain in GAINS:
        what = "False-positive rate" if gain == 0 else f"Power for +{round(gain * 100)} points"
        rows = []
        for s in PAIRED_SCENARIOS:
            for t in TASK_COUNTS:
                rows.append([SCENARIOS[s][2], str(t)] + [
                    pct(pc.loc[(s, t, n, gain), f"reject_{m}"], pc.loc[(s, t, n, gain), f"mc_se_{m}"])
                    for m in ("boot", "mcnemar", "ttest_ref") for n in SEED_COUNTS])
        header = ["scenario", "tasks"] + [f"{m} n={n}" for m in ("boot", "McNemar", "t-test ref")
                                          for n in SEED_COUNTS]
        out.append(f"{what} (%) at alpha = 0.05 (± 1 Monte Carlo SE)\n")
        out.append(markdown(header, rows) + "\n")
    vc = variance.set_index(["scenario", "n_tasks", "n_seeds", "component"])
    rows = []
    for s in SCENARIOS:
        for t in (20, 89):
            for n in (2, 3):
                cell = [SCENARIOS[s][2], str(t), str(n)]
                for comp in ("var_task", "var_seed", "icc"):
                    r = vc.loc[(s, t, n, comp)]
                    cell.append(f"{r['truth_pop']:.3f} / {r['mean_estimate']:.3f} ({100 * r['rel_bias_pop']:+.1f}%)")
                cell.append(pct(vc.loc[(s, t, n, "var_task"), "share_zero"]))
                rows.append(cell)
    out.append("variance_decomposition: truth / mean estimate (relative bias), and % of var_task estimates set to 0\n")
    out.append(markdown(["scenario", "tasks", "seeds", "var_task", "var_seed", "icc", "var_task = 0"], rows) + "\n")
    out.append("holm vs statsmodels and family-wise error rate\n")
    out.append(holm.to_string(index=False) + "\n")
    out.append("Inner bootstrap size check\n")
    out.append(nboot.to_string(index=False) + "\n")
    return "\n".join(out)


def provenance() -> dict:
    stats_file = Path(stats.__file__)
    harness = stats_file.parents[1]

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(harness), *args], capture_output=True, text=True,
                                   check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    import matplotlib
    import statsmodels

    return {"stats_py": str(stats_file), "stats_py_sha256": hashlib.sha256(stats_file.read_bytes()).hexdigest(),
            "harness_commit": git("rev-parse", "HEAD"),
            "stats_py_uncommitted_changes": bool(git("status", "--porcelain", "--", str(stats_file))),
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "statsmodels": statsmodels.__version__,
            "matplotlib": matplotlib.__version__, "platform": platform.platform()}


# ---- main --------------------------------------------------------------------------------------------------


def timed(fn, job: tuple) -> tuple:
    """Run one simulation cell; return its result and the CPU seconds it took (in whichever process ran it)."""
    started = time.process_time()
    result = fn(job)
    return result, time.process_time() - started


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-o", "--out", default=str(DEFAULT_OUT))
    ap.add_argument("--workers", type=int, default=1, help="processes (results do not depend on it)")
    ap.add_argument("--n-boot", type=int, default=1000, help="inner bootstrap size (toolkit default: 10,000)")
    ap.add_argument("--reps-coverage", type=int, default=2000)
    ap.add_argument("--reps-null", type=int, default=1000, help="replications per false-positive cell")
    ap.add_argument("--reps-power", type=int, default=500, help="replications per power cell")
    ap.add_argument("--reps-variance", type=int, default=1000)
    ap.add_argument("--reps-nboot", type=int, default=300)
    ap.add_argument("--holm-families", type=int, default=1000,
                    help="random families compared with statsmodels (about 16 ms each there)")
    ap.add_argument("--holm-null-families", type=int, default=20000, help="families per size for the FWER check")
    ap.add_argument("--quick", action="store_true", help="a tenth of every replication count (smoke test)")
    args = ap.parse_args()
    if args.quick:
        for name in ("reps_coverage", "reps_null", "reps_power", "reps_variance", "reps_nboot", "holm_families",
                     "holm_null_families"):
            setattr(args, name, max(20, getattr(args, name) // 10))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wall0, cpu0 = time.perf_counter(), time.process_time()

    for scenario, (a, b, _, _) in SCENARIOS.items():  # the logit-scale integral reproduces the Beta mean
        assert abs(shifted_mean(a, b, 0.0) - a / (a + b)) < 1e-9, scenario
    deltas = {(s, g): logit_shift(*SCENARIOS[s][:2], g) for s in PAIRED_SCENARIOS for g in GAINS}

    jobs = [(coverage_cell, (s, t, n, args.reps_coverage, args.n_boot))
            for s in SCENARIOS for t in TASK_COUNTS for n in SEED_COUNTS]
    jobs += [(paired_cell, (s, t, n, g, deltas[(s, g)], args.reps_null if g == 0 else args.reps_power, args.n_boot))
             for s in PAIRED_SCENARIOS for t in TASK_COUNTS for n in SEED_COUNTS for g in GAINS]
    jobs += [(variance_cell, (s, t, n, args.reps_variance)) for s in SCENARIOS for t in TASK_COUNTS
             for n in SEED_COUNTS]
    jobs += [(nboot_cell, (s, t, n, args.reps_nboot, args.n_boot, 10_000)) for s, t, n in NBOOT_CELLS]
    jobs.sort(key=lambda job: -job[1][1] * job[1][2] * (3 if job[0] is paired_cell else 1))  # big cells first

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [(fn, pool.submit(timed, fn, job)) for fn, job in jobs]
            results = [(fn, *future.result()) for fn, future in futures]
    else:
        results = [(fn, *timed(fn, job)) for fn, job in jobs]

    def collect(fn) -> list[dict]:
        rows = []
        for f, result, _ in results:
            if f is fn:
                rows.extend(result if isinstance(result, list) else [result])
        return rows

    def cpu_of(fn) -> float:
        return float(sum(cpu for f, _, cpu in results if f is fn))

    keys = ["scenario", "n_tasks", "n_seeds"]
    order = {s: i for i, s in enumerate(SCENARIOS)}
    coverage = pd.DataFrame(collect(coverage_cell)).sort_values(keys, key=lambda c: c.map(order) if c.name ==
                                                                "scenario" else c).reset_index(drop=True)
    paired = pd.DataFrame(collect(paired_cell)).sort_values(keys + ["true_gain_pop"], key=lambda c: c.map(order)
                                                            if c.name == "scenario" else c).reset_index(drop=True)
    variance = pd.DataFrame(collect(variance_cell))
    variance["_c"] = variance["component"].map({c: i for i, c in enumerate(
        ["var_task", "var_seed", "var_total", "icc", "share_disagree"])})
    variance = variance.sort_values(keys + ["_c"], key=lambda c: c.map(order) if c.name == "scenario" else c
                                    ).drop(columns="_c").reset_index(drop=True)
    nboot = pd.DataFrame(collect(nboot_cell))
    holm_started = time.process_time()
    holm = pd.DataFrame(holm_checks(args.holm_families, args.holm_null_families))
    holm_cpu = time.process_time() - holm_started

    for name, frame in (("coverage", coverage), ("paired_tests", paired), ("variance_decomposition", variance),
                        ("holm", holm), ("nboot_check", nboot)):
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    coverage_figure(coverage, out)

    cpu_cells = float(sum(cpu for _, _, cpu in results))
    cpu_main = time.process_time() - cpu0  # includes the cells only when they ran in this process
    wall = time.perf_counter() - wall0
    cpu_total = cpu_main + (cpu_cells if args.workers > 1 else 0.0)

    def headline(frame: pd.DataFrame, column: str, se: str) -> dict:
        return {f"{r.scenario}|T={r.n_tasks}|n={r.n_seeds}": [round(getattr(r, column), 4), round(getattr(r, se), 4)]
                for r in frame.itertuples()}

    summary = {
        "experiment": "statistics validation by simulation",
        "estimands": {
            "population": "E[p] = a/(a+b): tasks treated as a random sample from a population (what a task "
                          "bootstrap targets); headline",
            "fixed_set": "mean of the drawn tasks' true p_t: the target if a claim is only about these tasks; "
                         "coverage averaged over task sets"},
        "coverage_scoring": "an interval endpoint exactly equal to the truth counts as half a hit (a real true rate "
                            "is continuous; the simulated means 0.5 and 0.25 lie on the estimate's grid for some T); "
                            "headline lists are [value, Monte Carlo SE] except the closed-interval list, which is "
                            "[closed coverage, share of replications with an endpoint at the truth]",
        "settings": {"master_seed": MASTER_SEED, "n_boot_inner": args.n_boot, "alpha": ALPHA,
                     "reps_coverage": args.reps_coverage, "reps_null": args.reps_null,
                     "reps_power": args.reps_power, "reps_variance": args.reps_variance,
                     "reps_nboot": args.reps_nboot, "holm_families_vs_statsmodels": args.holm_families,
                     "holm_null_families_per_size": args.holm_null_families,
                     "task_counts": TASK_COUNTS, "seed_counts": SEED_COUNTS,
                     "scenarios": {s: {"a": v[0], "b": v[1], "label": v[2], "in_brief": v[3]}
                                   for s, v in SCENARIOS.items()},
                     "logit_shift_for_gain": {f"{s}|+{round(g * 100)}pp": round(d, 6) for (s, g), d in deltas.items()},
                     "quick": args.quick, "workers": args.workers},
        "runtime": {"wall_s": round(wall, 1), "cpu_s_total": round(cpu_total, 1),
                    "cpu_s_by_experiment": {
                        "coverage": round(cpu_of(coverage_cell), 1), "paired": round(cpu_of(paired_cell), 1),
                        "variance": round(cpu_of(variance_cell), 1), "nboot": round(cpu_of(nboot_cell), 1),
                        "holm": round(holm_cpu, 1)}},
        "provenance": provenance(),
        "headline": {
            "coverage_pop": headline(coverage, "coverage_pop", "mc_se_pop"),
            "coverage_pop_closed_and_share_endpoint_at_truth": headline(
                coverage, "coverage_pop_closed", "share_endpoint_at_truth_pop"),
            "coverage_fixed": headline(coverage, "coverage_fixed", "mc_se_fixed"),
            "fpr_paired_bootstrap": headline(paired[paired.true_gain_pop == 0], "reject_boot", "mc_se_boot"),
            "fpr_mcnemar": headline(paired[paired.true_gain_pop == 0], "reject_mcnemar", "mc_se_mcnemar"),
            "power5_paired_bootstrap": headline(paired[paired.true_gain_pop == 0.05], "reject_boot", "mc_se_boot"),
            "power5_mcnemar": headline(paired[paired.true_gain_pop == 0.05], "reject_mcnemar", "mc_se_mcnemar"),
            "power10_paired_bootstrap": headline(paired[paired.true_gain_pop == 0.10], "reject_boot", "mc_se_boot"),
            "power10_mcnemar": headline(paired[paired.true_gain_pop == 0.10], "reject_mcnemar", "mc_se_mcnemar"),
            "holm_max_abs_diff_vs_statsmodels": float(holm["max_abs_diff"].max()),
            "holm_decision_mismatches": int(holm["families_with_decision_mismatch"].fillna(0).sum())},
        "files": ["coverage.csv", "paired_tests.csv", "variance_decomposition.csv", "holm.csv", "nboot_check.csv",
                  "coverage.pdf", "coverage.png"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(report(coverage, paired, variance, holm, nboot))
    print(f"wall {wall:.0f} s, CPU {cpu_total:.0f} s ({args.workers} worker(s)); outputs in {out}")


if __name__ == "__main__":
    main()
