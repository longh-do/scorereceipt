"""Report: the tables and the figure a paper needs from a trial table.

    from scorereceipt import report
    paths = report.write_report(trials, by=["model", "effort"], out_dir="paper/generated")

or ``scorereceipt report trials.parquet --by model effort -o paper/generated``.

Files written to ``out_dir``:

* ``scores.csv`` and ``scores.tex``: one row per arm (a combination of the ``by`` columns): tasks, finished and scored
  trials, the valid-only score (task-macro pass rate with a 95% task bootstrap interval), the all-attempts rate
  (Harbor's own job mean: every trial without a reward counts as 0), infrastructure failures, refusals, and cost per
  trial and per solved task.
* ``failures.csv`` and ``failures.tex``: finished trials per arm by how they ended.
* ``variance.csv``: between-task and seed variance per arm, and the share of repeated tasks whose seeds disagree.
* ``paired.csv``: every pair of arms that shares tasks, compared with the paired bootstrap and the exact McNemar test;
  p-values are Holm-adjusted within each method.
* ``scores.pdf`` and ``scores.png``: each arm's valid-only score with its interval, next to its all-attempts rate.

Only finished trials are used (running ones are left out). Statistics come from ``scorereceipt.stats``.
"""
from __future__ import annotations

import itertools
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scorereceipt import stats
from scorereceipt.collect import AGENT_CAUSES, INFRA_CAUSES

# How a finished trial ended, in the order the failures table shows them.
OUTCOME_COLUMNS = ["passed", "failed", "agent_exhausted_budget", "agent_refused_task", "verifier_error",
                   "sandbox_failed", "model_provider_failed", "harbor_failed", "cancelled", "unclassified"]
OKABE_ITO = {"blue": "#0072B2", "vermillion": "#D55E00", "grey": "#999999"}


def _finished(trials: pd.DataFrame) -> pd.DataFrame:
    return trials[trials["outcome"] != "running"].copy()


def _groups(df: pd.DataFrame, by: Sequence[str]):
    if not by:
        yield (), df
        return
    for key, part in df.groupby(list(by), dropna=False, sort=True):
        yield (key if isinstance(key, tuple) else (key,)), part


def arm_label(key: Sequence[Any]) -> str:
    parts = []
    for v in key:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        s = str(v)
        parts.append(s.rsplit("/", 1)[-1])
    return " ".join(parts) or "all"


def how_ended(df: pd.DataFrame) -> pd.Series:
    """One label per finished trial: passed, failed, or the failure cause that ended it."""
    cause = df["failure_cause"].astype("object")
    label = pd.Series("unclassified", index=df.index, dtype="object")
    scored = df["scored"].astype(bool)
    success = df["success"].fillna(False).astype(bool)
    label[scored & success] = "passed"
    label[scored & ~success] = "failed"
    model_side = scored & ~success & cause.isin(AGENT_CAUSES)
    label[model_side] = cause[model_side]
    unscored = ~scored
    label[unscored & (df["outcome"] == "verifier_error")] = "verifier_error"
    infra = unscored & cause.isin(INFRA_CAUSES)
    label[infra] = cause[infra]
    return label


def score_table(trials: pd.DataFrame, by: Sequence[str], *, n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """One row per arm; see the module docstring for the columns."""
    by = list(by)
    df = _finished(trials)
    rows = []
    for key, part in _groups(df, by):
        scored = part[part["scored"].astype(bool)]
        ended = how_ended(part)
        n_pass = int(scored["success"].fillna(False).astype(bool).sum())
        cost = part["cost_usd"].astype(float)
        row: dict[str, Any] = dict(zip(by, key))
        if "seed" in part.columns and part["seed"].notna().any():
            seeds = int(part["seed"].nunique())  # distinct seeds; a re-run of the same seed is not another seed
        else:
            seeds = int(scored.groupby("task_id").size().max()) if len(scored) else 0
        row.update(arm=arm_label(key), tasks=int(part["task_id"].nunique()), finished=len(part), scored=len(scored),
                   passed=n_pass, seeds=seeds,
                   valid_only=n_pass / len(scored) if len(scored) else np.nan,
                   all_attempts=n_pass / len(part) if len(part) else np.nan,
                   infra_failures=int(ended.isin(INFRA_CAUSES).sum()),
                   refused=int((ended == "agent_refused_task").sum()),
                   cost_total=float(cost.fillna(0).sum()),
                   cost_per_trial=float(cost.mean()) if cost.notna().any() else np.nan,
                   cost_per_solved=float(cost.fillna(0).sum() / n_pass) if n_pass else np.nan)
        if len(scored):
            ci = stats.bootstrap_ci(scored.assign(_arm=1), ["_arm"], n_boot=n_boot, seed=seed).iloc[0]
            row.update(task_macro=float(ci["estimate"]), lo=float(ci["lo"]), hi=float(ci["hi"]))
        else:
            row.update(task_macro=np.nan, lo=np.nan, hi=np.nan)
        rows.append(row)
    cols = [*by, "arm", "tasks", "seeds", "finished", "scored", "passed", "task_macro", "lo", "hi", "valid_only",
            "all_attempts", "infra_failures", "refused", "cost_total", "cost_per_trial", "cost_per_solved"]
    return pd.DataFrame(rows, columns=cols)


def failure_table(trials: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """Finished trials per arm by how they ended (columns ``OUTCOME_COLUMNS`` that occur, plus ``total``)."""
    by = list(by)
    df = _finished(trials)
    df = df.assign(_ended=how_ended(df), _arm=[arm_label(k) for k in
                                               (df[by].itertuples(index=False, name=None) if by else [()] * len(df))])
    table = pd.crosstab(df["_arm"], df["_ended"])
    table = table[[c for c in OUTCOME_COLUMNS if c in table.columns]]
    table["total"] = table.sum(axis=1)
    table.index.name = "arm"
    return table.reset_index()


def paired_table(trials: pd.DataFrame, by: Sequence[str], *, n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Every pair of arms that shares at least one task with scored trials: paired bootstrap and McNemar."""
    by = list(by)
    df = _finished(trials)
    keys = [k for k, part in _groups(df, by) if part["scored"].astype(bool).any()]
    rows = []
    for ka, kb in itertools.combinations(keys, 2):
        a, b = dict(zip(by, ka)), dict(zip(by, kb))
        a = {c: (None if isinstance(v, float) and np.isnan(v) else v) for c, v in a.items()}
        b = {c: (None if isinstance(v, float) and np.isnan(v) else v) for c, v in b.items()}
        try:
            pb = stats.paired_bootstrap(df, a, b, n_boot=n_boot, seed=seed)
            mc = stats.mcnemar(df, a, b)
        except ValueError:
            continue
        rows.append({"arm_a": arm_label(ka), "arm_b": arm_label(kb), "n_tasks": pb.n_tasks, "diff": pb.diff,
                     "lo": pb.lo, "hi": pb.hi, "p_bootstrap": pb.p_value, "p_mcnemar": mc.p_value,
                     "a_pass_b_fail": mc.detail.get("a_pass_b_fail"), "a_fail_b_pass": mc.detail.get("a_fail_b_pass")})
    out = pd.DataFrame(rows, columns=["arm_a", "arm_b", "n_tasks", "diff", "lo", "hi", "p_bootstrap", "p_mcnemar",
                                      "a_pass_b_fail", "a_fail_b_pass"])
    if len(out):
        out["p_bootstrap_holm"] = stats.holm(out["p_bootstrap"].tolist())
        out["p_mcnemar_holm"] = stats.holm(out["p_mcnemar"].tolist())
    return out


def _pct(x: float) -> str:
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def _usd(x: float) -> str:
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"\\${x:.3f}"


def _tex(s: str) -> str:
    return str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def scores_latex(table: pd.DataFrame) -> str:
    """Table rows (booktabs, no environment) for ``score_table``: arm, tasks, scored/finished, valid-only with
    interval, all-attempts, infrastructure failures, cost per solved task."""
    lines = []
    for _, r in table.iterrows():
        lines.append(f"{_tex(r['arm'])} & {r['tasks']} & {r['scored']}/{r['finished']} & "
                     f"{_pct(r['task_macro'])} [{_pct(r['lo'])}, {_pct(r['hi'])}] & {_pct(r['all_attempts'])} & "
                     f"{r['infra_failures']} & {_usd(r['cost_per_solved'])} \\\\")
    return "\n".join(lines) + "\n"


def failures_latex(table: pd.DataFrame) -> str:
    cols = [c for c in table.columns if c != "arm"]
    return "\n".join(f"{_tex(r['arm'])} & " + " & ".join(str(int(r[c])) for c in cols) + " \\\\"
                     for _, r in table.iterrows()) + "\n"


def score_figure(table: pd.DataFrame, path: Path | str, *, title: str | None = None) -> list[Path]:
    """Dot plot: valid-only task-macro score with its 95% interval (filled) and the all-attempts rate (open)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = table.dropna(subset=["task_macro"]).reset_index(drop=True)
    height = 0.6 + 0.32 * max(len(t), 1)
    fig, ax = plt.subplots(figsize=(3.3, height))
    y = np.arange(len(t))[::-1]
    ax.errorbar(100 * t["task_macro"], y, xerr=[100 * (t["task_macro"] - t["lo"]), 100 * (t["hi"] - t["task_macro"])],
                fmt="o", color=OKABE_ITO["blue"], ms=4, capsize=2, lw=1, label="valid trials (95% CI)")
    ax.plot(100 * t["all_attempts"], y, "D", mfc="none", mec=OKABE_ITO["vermillion"], ms=4,
            label="all trials (Harbor's mean)")
    ax.set_yticks(y)
    ax.set_yticklabels(t["arm"], fontsize=7)
    ax.set_xlabel("pass rate (%)", fontsize=8)
    ax.set_xlim(0, 100)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", color="#dddddd", lw=0.5)
    ax.legend(fontsize=6, loc="lower right", frameon=False)
    if title:
        ax.set_title(title, fontsize=8)
    fig.tight_layout()
    path = Path(path)
    written = []
    for ext in (".pdf", ".png"):
        p = path.with_suffix(ext)
        fig.savefig(p, dpi=200)
        written.append(p)
    plt.close(fig)
    return written


def write_report(trials: pd.DataFrame, by: Sequence[str], out_dir: Path | str, *, n_boot: int = 10_000,
                 seed: int = 0, title: str | None = None) -> dict[str, Path]:
    """Write every table and the figure (see the module docstring) and return their paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores = score_table(trials, by, n_boot=n_boot, seed=seed)
    failures = failure_table(trials, by)
    variance = stats.variance_decomposition(_finished(trials), list(by))
    paired = paired_table(trials, by, n_boot=n_boot, seed=seed)
    paths = {"scores.csv": out / "scores.csv", "scores.tex": out / "scores.tex", "failures.csv": out / "failures.csv",
             "failures.tex": out / "failures.tex", "variance.csv": out / "variance.csv", "paired.csv": out / "paired.csv"}
    scores.to_csv(paths["scores.csv"], index=False)
    paths["scores.tex"].write_text(scores_latex(scores))
    failures.to_csv(paths["failures.csv"], index=False)
    paths["failures.tex"].write_text(failures_latex(failures))
    variance.to_csv(paths["variance.csv"], index=False)
    paired.to_csv(paths["paired.csv"], index=False)
    for p in score_figure(scores, out / "scores", title=title):
        paths[p.name] = p
    return paths
