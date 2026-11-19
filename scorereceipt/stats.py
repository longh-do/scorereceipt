"""Statistics on the trial table: pass rates, bootstrap intervals, paired tests, variance split, cost.

    import pandas as pd
    from scorereceipt import stats

    trials = pd.read_parquet("results/trials.parquet")     # written by scorereceipt.collect
    by = ["endpoint_id", "effort"]                             # one group (table row) per system
    stats.pass_rate(trials, by)                # n_trials, n_tasks, n_pass, pass_rate, task_macro
    stats.bootstrap_ci(trials, by)             # estimate, lo, hi, n_tasks, n_trials
    stats.variance_decomposition(trials, by)   # var_task, var_seed, var_total, icc, share_disagree, ...
    stats.cost_per_success(trials, by)         # total_cost, cost_per_success, mean_cost, ...

    a = {"endpoint_id": "anthropic/claude-haiku-5-5"}          # an arm: column -> value
    b = {"endpoint_id": "fireworks/kimi-k3"}
    r = stats.paired_bootstrap(trials, a, b)   # PairedResult: diff (a minus b), lo, hi, p_value, n_tasks
    m = stats.mcnemar(trials, a, b)            # PairedResult: exact test on task-level majority outcomes
    stats.holm([r.p_value, 0.03, 0.2])         # Holm-adjusted p-values for a family of comparisons

What is read from the table (``scorereceipt.schema.TrialRecord``, one row per agent attempt):

* ``scored``: only rows where it is True are used anywhere in this module. Infrastructure failures and
  running trials say nothing about the model, so they are dropped first.
* ``success``: the 0/1 outcome of a scored trial.
* ``task_id``: the task. Several scored rows of one task inside one group are that task's repeats, called
  seeds here (the ``seed`` column itself is never read; any row counts as one repeat).
* ``cost_usd`` and ``cost_source``: only by ``cost_per_success``.
* the columns named in ``by`` or in the arm selectors.

Groups and arms. ``by`` lists the columns whose value combinations form the groups, typically one group per
system. Rows with a missing value in a ``by`` column form a group of their own; ``by=[]`` treats the whole
table as one group. Functions that return a table give a flat DataFrame with the ``by`` columns first and
one row per group in sorted key order; a group without any scored trial does not appear. An arm is the set
of rows matching a selector dict such as ``{"endpoint_id": "x", "effort": "high"}`` (a value of None selects
rows where that column is missing).

Two pass rates. ``pass_rate`` is passes over trials. ``task_macro`` is the mean over tasks of each task's own
pass rate, so every task weighs the same however many repeats it got. They are equal when all tasks have the
same number of scored repeats. Intervals and paired comparisons are about ``task_macro``.

Intervals and tests. ``bootstrap_ci`` resamples tasks with replacement and averages the drawn tasks' observed
pass rates (the cluster bootstrap); a task's trials are not redrawn, because its observed rate already carries
the seed noise. With one scored trial per task, or when every task has the same pass rate (nothing to resample), it
reports Wilson's score interval instead: a percentile bootstrap of a 0/1 mean under-covers on
small task sets and claims certainty when every outcome agrees. ``paired_bootstrap`` gives the interval of the
difference from the same task resampling, shared by both arms, and its p-value from the exact sign-flip
(randomization) test on the per-task differences, which with one trial per task is the exact McNemar test.
These choices follow a simulation check of an earlier two-stage design (``docs/statistics.md``). Results
depend only on the group's data and ``seed``: the same call gives the same numbers, and a group's interval does
not change when rows are reordered or other groups are added.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import binom, norm

TASK = "task_id"  # the default cluster: trials of one task are repeats of each other
PAIRED_ALPHA = 0.05  # paired_bootstrap reports a 95% interval (its signature takes no alpha)

_BLOCK = 1 << 20  # resampled (replicate, task) cells drawn at a time, to bound memory
EXACT_SIGN_FLIP_MAX = 16  # up to this many non-zero task differences the sign-flip test enumerates every sign
_TIE = 1e-12  # resampled differences closer to zero than this count as zero

_Counts = tuple[np.ndarray, np.ndarray]  # per task: scored trials (n) and passes among them (k)


class PairedResult(BaseModel):
    """Arm ``a`` compared with arm ``b`` on the tasks for which both have scored trials."""

    model_config = ConfigDict(extra="forbid")

    diff: float = Field(description="a minus b, in pass-rate units (0.10 = ten points)")
    lo: float | None = Field(default=None, description="lower end of the interval for diff; None if none")
    hi: float | None = Field(default=None, description="upper end of the interval for diff; None if none")
    p_value: float = Field(description="two-sided p-value against 'no difference'")
    n_tasks: int = Field(description="tasks with scored trials in both arms")
    method: str = Field(description="'paired_bootstrap' or 'mcnemar_exact'")
    detail: dict[str, Any] = Field(default_factory=dict, description="method-specific counts and settings")


# ---- shared helpers ----------------------------------------------------------------------------------------


def _scored(trials: pd.DataFrame) -> pd.DataFrame:
    """The rows that count: finished trials that are not infrastructure failures."""
    return trials.loc[trials["scored"].to_numpy(dtype=bool)]


def _task_counts(trials: pd.DataFrame, by: list[str], cluster: str) -> pd.DataFrame:
    """Scored trials reduced to one row per (group, task) with ``n`` trials, of which ``k`` passed.

    Every statistic of a 0/1 outcome used in this module is a function of these counts.
    """
    keys = list(dict.fromkeys([*by, cluster]))  # ``by`` may itself name the task column
    outcomes = _scored(trials).groupby(keys, dropna=False, sort=True)["success"]
    return outcomes.agg(n="size", k="sum").reset_index()


def _split(frame: pd.DataFrame, by: list[str]) -> Iterator[tuple[tuple, pd.DataFrame]]:
    """The frame's groups as (key, rows) in sorted key order; the whole frame, key (), if ``by`` is empty."""
    if by:
        yield from frame.groupby(by, dropna=False, sort=True)
    elif len(frame):
        yield (), frame


def _arrays(counts: pd.DataFrame, suffix: str = "") -> _Counts:
    """The ``n`` and ``k`` columns of per-task counts as integer arrays."""
    return counts[f"n{suffix}"].to_numpy(dtype=np.int64), counts[f"k{suffix}"].to_numpy(dtype=np.int64)


def _per_group(trials: pd.DataFrame, by: list[str], cluster: str, columns: list[str],
               summarise: Callable[[np.ndarray, np.ndarray], tuple]) -> pd.DataFrame:
    """One row per group: the ``by`` values, then ``summarise(n, k)`` of the group's per-task counts."""
    by = list(by)
    rows = [(*key, *summarise(*_arrays(part))) for key, part in _split(_task_counts(trials, by, cluster), by)]
    return pd.DataFrame(rows, columns=[*by, *columns])


def _macro(n: np.ndarray, k: np.ndarray) -> float:
    """Mean over tasks of each task's pass rate."""
    return float(np.mean(k / n))


def _resample(arms: Sequence[_Counts], n_boot: int, seed: int) -> np.ndarray:
    """``n_boot`` cluster-bootstrap resamples of ``task_macro`` for each arm; shape (number of arms, n_boot).

    Each resample draws as many tasks as there are, with replacement, and averages the drawn tasks' observed
    pass rates. All arms share the draw (they must list the same tasks in the same order), which keeps a
    comparison paired. A task's trials are not redrawn: its observed rate already carries the seed noise, and
    redrawing would count that noise twice (intervals too wide, paired tests too cautious).
    """
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    rng = np.random.default_rng(seed)
    n_tasks = len(arms[0][0])
    out = np.empty((len(arms), n_boot))
    step = max(1, _BLOCK // n_tasks)
    for start in range(0, n_boot, step):
        size = min(step, n_boot - start)
        drawn = rng.integers(0, n_tasks, size=(size, n_tasks))
        for i, (n, k) in enumerate(arms):
            out[i, start:start + size] = (k / n)[drawn].mean(axis=1)
    return out


def _widen(estimate: float, lo: float, hi: float, n_tasks: int, bounds: tuple[float, float]) -> tuple[float, float]:
    """Stretch a percentile interval around the estimate by sqrt(T / (T - 1)), the finite-sample correction: the
    bootstrap spread of a mean of T clusters is the plug-in one, smaller than the unbiased one by (T - 1) / T."""
    scale = float(np.sqrt(n_tasks / (n_tasks - 1))) if n_tasks > 1 else 1.0
    return (max(bounds[0], estimate - scale * (estimate - lo)), min(bounds[1], estimate + scale * (hi - estimate)))


def wilson(passes: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson's score interval for a proportion of ``passes`` out of ``n`` (``passes`` may be fractional)."""
    z = float(norm.ppf(1 - alpha / 2))
    p = passes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _sign_flip_p(differences: np.ndarray, n_perm: int, seed: int) -> tuple[float, str]:
    """Two-sided p-value of the paired sign-flip test: under "no difference" each task's difference is as
    likely to have either sign. Exact up to ``EXACT_SIGN_FLIP_MAX`` non-zero differences, else Monte Carlo
    with one added to count and total."""
    d = differences[np.abs(differences) > _TIE]
    if len(d) == 0:
        return 1.0, "sign_flip_exact"
    observed = abs(d.sum()) - _TIE
    if len(d) <= EXACT_SIGN_FLIP_MAX:
        bits = (np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1
        sums = np.abs(((2 * bits - 1) * d).sum(axis=1))
        return float((sums >= observed).mean()), "sign_flip_exact"
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    step = max(1, _BLOCK // len(d))
    while done < n_perm:
        size = min(step, n_perm - done)
        signs = rng.integers(0, 2, size=(size, len(d))) * 2 - 1
        hits += int((np.abs((signs * d).sum(axis=1)) >= observed).sum())
        done += size
    return min(1.0, (hits + 1) / (n_perm + 1)), "sign_flip_monte_carlo"


def _select(trials: pd.DataFrame, where: dict[str, Any]) -> pd.DataFrame:
    """Rows whose columns equal the selector's values; None selects rows where the column is missing."""
    keep = np.ones(len(trials), dtype=bool)
    for column, value in where.items():
        match = trials[column].isna() if value is None else (trials[column] == value).fillna(False)
        keep &= match.to_numpy(dtype=bool)
    return trials.loc[keep]


def _paired(trials: pd.DataFrame, a: dict[str, Any], b: dict[str, Any],
            cluster: str) -> tuple[_Counts, _Counts, dict[str, int]]:
    """Per-task counts of arms ``a`` and ``b`` on the tasks both have scored trials for (same task order),
    and how many further tasks each arm has on its own."""
    arms = {}
    for name, where in (("a", a), ("b", b)):
        counts = _task_counts(_select(trials, where), [], cluster)
        if counts.empty:
            raise ValueError(f"arm {name} has no scored trials: {where}")
        arms[name] = counts.set_index(cluster).add_suffix(f"_{name}")
    both = arms["a"].join(arms["b"], how="inner").sort_index()
    if both.empty:
        raise ValueError("the two arms share no task with scored trials")
    alone = {f"tasks_only_{name}": len(arms[name]) - len(both) for name in ("a", "b")}
    return _arrays(both, "_a"), _arrays(both, "_b"), alone


# ---- pass rates and intervals ------------------------------------------------------------------------------


def pass_rate(trials: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Pass rates per group over scored trials.

    Columns after ``by``: ``n_trials`` (scored trials), ``n_tasks`` (distinct tasks among them), ``n_pass``,
    ``pass_rate`` (n_pass / n_trials) and ``task_macro`` (mean over tasks of each task's own pass rate).
    """
    def summarise(n: np.ndarray, k: np.ndarray) -> tuple:
        return int(n.sum()), len(n), int(k.sum()), k.sum() / n.sum(), _macro(n, k)

    columns = ["n_trials", "n_tasks", "n_pass", "pass_rate", "task_macro"]
    return _per_group(trials, by, TASK, columns, summarise)


def bootstrap_ci(trials: pd.DataFrame, by: list[str], *, cluster: str = TASK, n_boot: int = 10_000,
                 alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Interval for each group's ``task_macro``: a cluster bootstrap over tasks, or Wilson's interval.

    Each of the ``n_boot`` resamples draws tasks (``cluster`` values) with replacement and averages their
    observed pass rates; ``lo`` and ``hi`` are its alpha/2 and 1 - alpha/2 quantiles (95% by default), stretched
    around the estimate by sqrt(T / (T - 1)) for T tasks (the finite-sample correction). When
    every task has one scored trial, or every task has the same pass rate (nothing to resample), the interval is
    Wilson's for the task-level proportion instead. Columns after ``by``: ``estimate`` (the
    observed ``task_macro``), ``lo``, ``hi``, ``n_tasks``, ``n_trials`` and ``interval`` ("bootstrap" or
    "wilson"). The same ``seed`` gives the same numbers.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")

    def summarise(n: np.ndarray, k: np.ndarray) -> tuple:
        estimate = _macro(n, k)
        if n_boot < 1:
            raise ValueError("n_boot must be at least 1")
        if not (n == 1).all() and np.ptp(k / n) > _TIE:
            lo, hi = np.quantile(_resample([(n, k)], n_boot, seed)[0], [alpha / 2, 1 - alpha / 2])
            lo, hi = _widen(estimate, float(lo), float(hi), len(n), (0.0, 1.0))
            return estimate, lo, hi, len(n), int(n.sum()), "bootstrap"
        lo, hi = wilson(estimate * len(n), len(n), alpha)
        return estimate, lo, hi, len(n), int(n.sum()), "wilson"

    columns = ["estimate", "lo", "hi", "n_tasks", "n_trials", "interval"]
    return _per_group(trials, by, cluster, columns, summarise)


# ---- paired comparisons ------------------------------------------------------------------------------------


def paired_bootstrap(trials: pd.DataFrame, a: dict[str, Any], b: dict[str, Any], *, cluster: str = TASK,
                     n_boot: int = 10_000, seed: int = 0) -> PairedResult:
    """Difference in ``task_macro`` between two arms on the tasks both ran: a paired interval and test.

    ``a`` and ``b`` select the arms (column -> value). Only tasks with scored trials in both arms count.
    The interval ``lo``..``hi`` (95%) comes from resampling those tasks with replacement, once for both arms,
    and differencing the arms' mean observed rates (stretched by sqrt(T / (T - 1)), as in ``bootstrap_ci``). The two-sided ``p_value`` comes from the sign-flip test on
    the per-task differences of observed rates (``detail["p_method"]``): exact up to ``EXACT_SIGN_FLIP_MAX``
    tasks that differ, else ``n_boot`` random sign patterns. With one trial per task it equals the exact
    McNemar test on the discordant tasks. ``detail`` also holds both arms' rates and trial counts, the
    settings, and how many tasks only one arm has.
    Raises ValueError when an arm has no scored trial or the arms share no task.
    """
    arm_a, arm_b, alone = _paired(trials, a, b, cluster)
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    resampled = _resample([arm_a, arm_b], n_boot, seed)
    diffs = resampled[0] - resampled[1]
    rate_a, rate_b = _macro(*arm_a), _macro(*arm_b)
    lo, hi = np.quantile(diffs, [PAIRED_ALPHA / 2, 1 - PAIRED_ALPHA / 2])
    lo, hi = _widen(rate_a - rate_b, float(lo), float(hi), len(arm_a[0]), (-1.0, 1.0))
    per_task = arm_a[1] / arm_a[0] - arm_b[1] / arm_b[0]
    p_value, p_method = _sign_flip_p(per_task, n_boot, seed)
    return PairedResult(
        diff=rate_a - rate_b, lo=float(lo), hi=float(hi), p_value=p_value,
        n_tasks=len(arm_a[0]), method="paired_bootstrap",
        detail={"rate_a": rate_a, "rate_b": rate_b, "n_trials_a": int(arm_a[0].sum()),
                "n_trials_b": int(arm_b[0].sum()), **alone, "alpha": PAIRED_ALPHA, "n_boot": n_boot,
                "seed": seed, "p_method": p_method, "tasks_differing": int((abs(per_task) > _TIE).sum())},
    )


def mcnemar(trials: pd.DataFrame, a: dict[str, Any], b: dict[str, Any]) -> PairedResult:
    """Exact McNemar test on task-level majority outcomes of two arms.

    For every task with scored trials in both arms, an arm passes the task when more than half of its
    trials passed; a tie (exactly half) counts as a failure and is reported. The test then looks only at
    the discordant tasks: under "no difference" each is equally likely to favour either arm, so the
    two-sided p-value is the exact binomial one, min(1, 2 * P(X <= smaller count)) with X ~ Binomial(number
    of discordant tasks, 1/2); it is 1 when no task is discordant.

    ``diff`` is the share of tasks a passes minus the share b passes; ``lo`` and ``hi`` are None (the test
    gives no interval). ``detail`` holds ``a_pass_b_fail`` and ``a_fail_b_pass`` (the discordant counts),
    ``both_pass``, ``both_fail``, ``ties_a``, ``ties_b`` and how many tasks only one arm has.
    Raises ValueError when an arm has no scored trial or the arms share no task.
    """
    (n_a, k_a), (n_b, k_b), alone = _paired(trials, a, b, TASK)
    pass_a, pass_b = 2 * k_a > n_a, 2 * k_b > n_b
    a_only, b_only = int((pass_a & ~pass_b).sum()), int((~pass_a & pass_b).sum())
    return PairedResult(
        diff=(a_only - b_only) / len(n_a),
        p_value=min(1.0, 2 * float(binom.cdf(min(a_only, b_only), a_only + b_only, 0.5))),
        n_tasks=len(n_a), method="mcnemar_exact",
        detail={"a_pass_b_fail": a_only, "a_fail_b_pass": b_only, "both_pass": int((pass_a & pass_b).sum()),
                "both_fail": int((~pass_a & ~pass_b).sum()), "ties_a": int((2 * k_a == n_a).sum()),
                "ties_b": int((2 * k_b == n_b).sum()), **alone},
    )


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the order given.

    The i-th smallest of m p-values is multiplied by m - i + 1; the results are made non-decreasing in that
    order and capped at 1. Rejecting where the adjusted value is <= alpha keeps the chance of any false
    rejection in the family at or below alpha.
    """
    p = np.asarray(pvalues, dtype=float)
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("p-values must lie in [0, 1]")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted.tolist()


# ---- variance and cost -------------------------------------------------------------------------------------


def _variance_parts(n: np.ndarray, k: np.ndarray) -> tuple:
    """One-way random-effects ANOVA of a 0/1 outcome from per-task counts; see ``variance_decomposition``.

    With a tasks, N trials, task rates p_t = k_t / n_t and overall rate p = sum k_t / N:
        MS_between = sum n_t (p_t - p)^2 / (a - 1)      expected value: var_seed + n0 * var_task
        MS_within  = sum k_t (1 - p_t) / (N - a)        expected value: var_seed
        n0         = (N - sum n_t^2 / N) / (a - 1)      trials per task, adjusted for unequal counts
    """
    tasks, total = len(n), int(n.sum())
    rate = k / n
    ms_between = (n * (rate - k.sum() / total) ** 2).sum() / (tasks - 1) if tasks > 1 else np.nan
    ms_within = (k * (1 - rate)).sum() / (total - tasks) if total > tasks else np.nan
    n0 = (total - (n**2).sum() / total) / (tasks - 1) if tasks > 1 else np.nan
    var_task = (ms_between - ms_within) / n0
    if var_task < 0:  # tasks differ less than seed noise alone would make them: no task variance to report
        var_task = 0.0
    # With one trial per task MS_between estimates the sum of the two parts, and nothing else is known.
    var_total = var_task + ms_within if total > tasks else ms_between
    icc = var_task / var_total if var_total > 0 else np.nan
    repeated = int((n > 1).sum())
    share_disagree = ((k > 0) & (k < n)).sum() / repeated if repeated else np.nan
    return tasks, total, var_task, ms_within, var_total, icc, repeated, share_disagree


def variance_decomposition(trials: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Split the variance of the 0/1 outcome into a between-task and a within-task (seed) part, per group.

    Uses the one-way random-effects ANOVA estimators, which allow tasks to have different numbers of trials.
    Columns after ``by``:

    * ``n_tasks``, ``n_trials``: scored trials and their tasks.
    * ``var_task``: variance of the tasks' true pass rates (between tasks); a negative estimate is reported
      as 0.
    * ``var_seed``: variance among repeats of the same task (within tasks).
    * ``var_total``: ``var_task + var_seed``, the variance of one trial on a randomly chosen task.
    * ``icc``: ``var_task / var_total``, the intraclass correlation, i.e. the task share of the variance
      (the seed share is ``1 - icc``).
    * ``n_tasks_repeated``: tasks with at least two scored trials.
    * ``share_disagree``: the share of those tasks whose trials do not all agree.

    What cannot be estimated is NaN: with one trial per task the two parts cannot be told apart
    (``var_seed``, ``var_task`` and ``icc`` are NaN, ``var_total`` is still given, ``share_disagree`` is NaN);
    with a single task there is no between-task part; ``icc`` is NaN when all trials have the same outcome.
    """
    columns = ["n_tasks", "n_trials", "var_task", "var_seed", "var_total", "icc", "n_tasks_repeated",
               "share_disagree"]
    return _per_group(trials, by, TASK, columns, _variance_parts)


def _cost_summary(cost: np.ndarray, passed: np.ndarray) -> tuple:
    """Cost figures of one group's scored trials; ``cost`` is NaN where the cost is unknown."""
    known = ~np.isnan(cost)
    cost, passed = cost[known], passed[known]
    n, n_pass = len(cost), int(passed.sum())
    total = cost.sum() if n else np.nan
    per_success = total / n_pass if n_pass else (np.inf if n else np.nan)
    return (n, int((~known).sum()), n_pass, total, per_success, total / n if n else np.nan,
            cost[passed].mean() if n_pass else np.nan, cost[~passed].mean() if n_pass < n else np.nan)


def cost_per_success(trials: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """What a success costs, per group, in USD, over scored trials whose cost is known.

    A cost is known when ``cost_usd`` is present and ``cost_source`` is not "none" (a zero from a provider
    library that has no price for the model is not a price). Trials with an unknown cost are left out of
    every figure and counted in ``n_missing_cost``; unscored trials are left out altogether, so this is the
    cost of scored attempts, not the bill. Columns after ``by``: ``n_trials`` (scored, cost known),
    ``n_missing_cost``, ``n_pass``, ``total_cost``, ``cost_per_success`` (total_cost / n_pass; inf when
    nothing passed), ``mean_cost`` (per trial), ``mean_cost_pass`` and ``mean_cost_fail`` (per passed and per
    failed trial). Figures are NaN where there is nothing to compute them from.
    """
    by = list(by)
    scored = _scored(trials)
    cost = scored["cost_usd"].astype(float)
    if "cost_source" in scored.columns:
        cost = cost.where(scored["cost_source"] != "none")
    scored = scored.assign(cost_usd=cost)
    rows = [(*key, *_cost_summary(part["cost_usd"].to_numpy(), part["success"].to_numpy(dtype=bool)))
            for key, part in _split(scored, by)]
    columns = ["n_trials", "n_missing_cost", "n_pass", "total_cost", "cost_per_success", "mean_cost",
               "mean_cost_pass", "mean_cost_fail"]
    return pd.DataFrame(rows, columns=[*by, *columns])
