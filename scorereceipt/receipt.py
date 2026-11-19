"""Receipts: everything behind one score, itemised, with a content hash.

    from scorereceipt.receipt import build_receipt, render_markdown
    r = build_receipt(trials, where={"model": "claude-sonnet-5-5", "effort": "high"}, registry=load_endpoints())
    print(render_markdown(r))

or ``scorereceipt receipt trials.parquet --where model=claude-sonnet-5-5 -o receipt.md``.

A receipt covers the trials of one arm (one model on one endpoint with one agent and its settings) and answers:
which host, which quantization, which harness and version, which tasks and dataset digest, how many seeds, what it
cost, how many trials failed for reasons that say nothing about the model, and what the score is under the two
conventions in use:

* **valid-only**: successes over scored trials; trials that ended for reasons that say nothing about the model
  (sandbox, provider or runner failures, cancellations) are left out;
* **all-attempts**: successes over every finished trial, so such a trial counts as 0. This is Harbor 0.25.0's own job
  mean (its ``Mean`` metric scores a trial without a reward as 0; Harbor deletes retried attempts, so each trial is
  its final attempt). On all 39 finished H0 jobs it equals Harbor's ``result.json`` mean exactly.

Two kinds of task problems are itemised, because they lower every agent's score alike:

* **documented defects** from the benchmark registry (``registry/benchmarks.yaml``), for example a verifier that
  cannot install its own test tools; tasks marked ``excluded_from_score`` are also left out of an extra score line;
* **reference-solution failures**: when oracle trials (``agent == "oracle"``) for the same tasks and sandbox are
  passed in, the tasks whose reference solution failed there are listed.

The 95% interval comes from ``scorereceipt.stats.bootstrap_ci``: a bootstrap over tasks, or Wilson's interval
with one trial per task. The receipt id is a
SHA-256 over the canonical JSON of the trial rows it was built from, so anyone holding the same trial table can
check that a published receipt matches it. It is a fingerprint, not a signature: it proves which rows, not who.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from scorereceipt import stats

HASH_COLUMNS = ("trial_id", "task_id", "model", "provider", "effort", "sampling", "seed", "sandbox", "outcome",
                "reward", "exception_type", "input_tokens", "cached_tokens", "output_tokens", "cost_usd", "dataset_ref",
                "task_digest", "harbor_version", "agent", "agent_version")


class Receipt(BaseModel):
    receipt_id: str
    generated_at: str
    arm: dict[str, Any]
    endpoint: dict[str, Any] = Field(default_factory=dict)
    benchmark: dict[str, Any] = Field(default_factory=dict)
    harness: dict[str, Any] = Field(default_factory=dict)
    counts: dict[str, int] = Field(default_factory=dict)
    score: dict[str, Any] = Field(default_factory=dict)
    failures: dict[str, int] = Field(default_factory=dict)
    usage: dict[str, Any] = Field(default_factory=dict)
    conformance: dict[str, Any] | None = None
    task_problems: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


def _clean(v: Any) -> Any:
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()
    return v


def receipt_hash(trials: pd.DataFrame) -> str:
    cols = [c for c in HASH_COLUMNS if c in trials.columns]
    rows = trials[cols].sort_values("trial_id") if "trial_id" in cols else trials[cols]
    payload = [{c: _clean(v) for c, v in zip(cols, rec)} for rec in rows.itertuples(index=False, name=None)]
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(blob.encode()).hexdigest()


def _distinct(df: pd.DataFrame, col: str) -> list[Any]:
    if col not in df.columns:
        return []
    return sorted({_clean(v) for v in df[col].tolist() if _clean(v) is not None}, key=str)


def _documented_defects(df: pd.DataFrame, benchmarks: Any) -> list[dict[str, Any]]:
    """Registry defects of the arm's tasks that apply on the sandboxes the arm used."""
    if benchmarks is None:
        return []
    names, versions = set(_distinct(df, "benchmark")), {str(v) for v in _distinct(df, "benchmark_version")}
    tasks, sandboxes = set(_distinct(df, "task_id")), set(_distinct(df, "sandbox"))
    out = []
    for b in benchmarks.values():
        if (names and b.benchmark not in names) or (versions and str(b.version) not in versions):
            continue
        for task in b.tasks:
            if task.name not in tasks:
                continue
            for d in task.defects:
                if d.sandboxes and not (set(d.sandboxes) & sandboxes):
                    continue
                out.append({"task": task.name, **d.model_dump(mode="json", exclude_none=True)})
    return out


def _oracle_failures(df: pd.DataFrame, oracle: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Tasks of the arm whose reference solution failed (scored, reward 0) on a sandbox the arm used."""
    if oracle is None or oracle.empty:
        return []
    o = oracle[(oracle["agent"] == "oracle") & oracle["scored"].astype(bool)]
    if "benchmark_version" in o.columns and df["benchmark_version"].notna().any():
        o = o[o["benchmark_version"].isin(df["benchmark_version"].dropna().unique())]
    o = o[o["task_id"].isin(df["task_id"].unique()) & o["sandbox"].isin(df["sandbox"].unique())]
    out = []
    for (task, sandbox), g in o.groupby(["task_id", "sandbox"]):
        ok = g["success"].astype(bool)
        if not ok.any():
            out.append({"task": task, "sandbox": sandbox, "oracle_trials": len(g)})
    return out


def _score_without(df: pd.DataFrame, tasks: set[str]) -> dict[str, Any] | None:
    rest = df[~df["task_id"].isin(tasks)]
    scored = rest[rest["scored"]]
    if not tasks or scored.empty:
        return None
    return {"valid_only": float(scored["success"].mean()), "all_attempts": float(rest["success"].sum() / len(rest)),
            "tasks_left_out": sorted(tasks)}


def build_receipt(trials: pd.DataFrame, *, where: Mapping[str, Any] | None = None, registry: Any = None,
                  conformance: Mapping[str, Any] | None = None, benchmarks: Any = None,
                  oracle: pd.DataFrame | None = None, n_boot: int = 10_000, seed: int = 0) -> Receipt:
    """Receipt for the trials matching ``where`` (column -> value). Running trials are left out.

    ``benchmarks`` (a ``BenchmarkRegistry``) adds documented task defects; ``oracle`` (trial rows of the
    reference-solution agent, for example the whole trial table) adds tasks whose reference solution failed.
    """
    df = trials.copy()
    for col, val in (where or {}).items():
        df = df[df[col].astype("string") == str(val)]
    df = df[df["outcome"] != "running"]
    if df.empty:
        raise ValueError(f"no finished trials match {dict(where or {})}")
    notes: list[str] = []
    arm = {c: (_distinct(df, c)[0] if len(_distinct(df, c)) == 1 else _distinct(df, c))
           for c in ("agent", "model", "provider", "endpoint_id", "effort", "sampling", "task_variant")}
    if any(isinstance(v, list) and len(v) > 1 for v in arm.values()):
        notes.append("These trials mix more than one setting (see lists above); a receipt should cover one arm.")
    endpoint: dict[str, Any] = {"quantization": _distinct(df, "quantization") or ["not disclosed"]}
    ep_id = arm.get("endpoint_id") or (f"{arm['provider']}/{arm['model']}" if isinstance(arm.get("provider"), str)
                                       and isinstance(arm.get("model"), str) else None)
    if registry is not None and isinstance(ep_id, str) and ep_id in registry:
        ep = registry[ep_id]
        endpoint.update(id=ep.id, provider=ep.provider, base_url=ep.base_url, api_format=ep.api_format, maker=ep.maker,
                        released=str(ep.released) if ep.released else None,
                        prices_usd_per_million=ep.prices.model_dump() if ep.prices else None,
                        reference_api=ep.reference)
        if endpoint["quantization"] == ["not disclosed"] and ep.quantization:
            endpoint["quantization"] = [ep.quantization]
    started, ended = df["started_at"].min(), df["ended_at"].max()
    benchmark = {"benchmark": _distinct(df, "benchmark"), "version": _distinct(df, "benchmark_version"),
                 "dataset": _distinct(df, "dataset"), "dataset_ref": _distinct(df, "dataset_ref"),
                 "tasks": int(df["task_id"].nunique())}
    harness = {"agent_version": _distinct(df, "agent_version"), "harbor_version": _distinct(df, "harbor_version"),
               "sandbox": _distinct(df, "sandbox"), "jobs": _distinct(df, "job_name"),
               "first_trial": _clean(started), "last_trial": _clean(ended)}
    scored = df[df["scored"]]
    seeds = _distinct(df, "seed")
    counts = {"trials": len(df), "scored": len(scored), "passed": int(scored["success"].sum()),
              "seeds": len(seeds) if seeds else int(df.groupby("task_id").size().max())}
    failures = {k: int(v) for k, v in df["failure_cause"].fillna("none").value_counts().items() if k != "none"}
    failures["verifier_error"] = int((df["outcome"] == "verifier_error").sum())
    score: dict[str, Any] = {}
    if len(scored):
        ci = stats.bootstrap_ci(scored.assign(_arm=1), ["_arm"], n_boot=n_boot, seed=seed).iloc[0]
        score = {"valid_only": float(scored["success"].mean()), "task_macro": float(ci["estimate"]),
                 "ci95": [float(ci["lo"]), float(ci["hi"])], "interval": str(ci["interval"]),
                 "all_attempts": float(df["success"].sum() / len(df)),
                 "tasks_with_scored_trials": int(scored["task_id"].nunique())}
        if counts["seeds"] > 1:
            per_task = scored.groupby("task_id")["success"].agg(["min", "max", "size"])
            multi = per_task[per_task["size"] > 1]
            if len(multi):
                score["share_tasks_seeds_disagree"] = float((multi["min"] != multi["max"]).mean())
    task_problems: dict[str, Any] = {}
    defects = _documented_defects(df, benchmarks)
    oracle_failed = _oracle_failures(df, oracle)
    if defects:
        task_problems["documented"] = defects
        excluded = {d["task"] for d in defects if d.get("excluded_from_score")}
        without = _score_without(df, excluded)
        if without and score:
            score["without_broken_tasks"] = without
    if oracle_failed:
        task_problems["reference_solution_failed"] = oracle_failed
    cost = df["cost_usd"]
    usage = {"cost_total_usd": float(cost.fillna(0).sum()), "cost_mean_usd": float(cost.mean()) if cost.notna().any() else None,
             "cost_per_solved_task_usd": float(cost.fillna(0).sum() / counts["passed"]) if counts["passed"] else None,
             "input_tokens_mean": float(df["input_tokens"].astype(float).mean()),
             "cached_share": float(df["cached_tokens"].astype(float).sum() / max(df["input_tokens"].astype(float).sum(), 1.0)),
             "output_tokens_mean": float(df["output_tokens"].astype(float).mean()),
             "turns_mean": float(df["n_turns"].astype(float).mean()),
             "cost_source": _distinct(df, "cost_source")}
    if "n_empty_replies" in df.columns and df["n_empty_replies"].fillna(0).sum() > 0:
        usage["empty_replies"] = int(df["n_empty_replies"].fillna(0).sum())
        notes.append("Empty replies (refusals) were priced by LiteLLM; a provider may not bill some of them.")
    return Receipt(receipt_id=receipt_hash(df), generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
                   arm=arm, endpoint=endpoint, benchmark=benchmark, harness=harness, counts=counts, score=score,
                   failures=failures, usage=usage, conformance=dict(conformance) if conformance else None,
                   task_problems=task_problems, notes=notes)


def _fmt(v: Any) -> str:
    if v is None or v == []:
        return "-"
    if isinstance(v, list):
        return ", ".join(_fmt(x) for x in v)
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return ", ".join(f"{k} {_fmt(x)}" for k, x in v.items() if x is not None)
    return str(v)


def _when(v: Any) -> str:
    """An ISO timestamp as 'YYYY-MM-DD HH:MM UTC' (the receipt keeps the full value in its JSON)."""
    if not v:
        return "-"
    try:
        ts = pd.Timestamp(v)
        ts = ts.tz_convert("UTC") if ts.tzinfo else ts
        return ts.strftime("%Y-%m-%d %H:%M UTC")
    except (ValueError, TypeError):
        return str(v)


def render_markdown(r: Receipt) -> str:
    s = r.score
    model = r.arm.get("model")
    model = model.rsplit("/", 1)[-1] if isinstance(model, str) else model
    lines = [f"# Receipt `{r.receipt_id[:19]}…`", "",
             (f"**{_fmt(model)}** via **{_fmt(r.endpoint.get('provider') or r.arm.get('provider'))}**, "
              f"agent {_fmt(r.arm.get('agent'))}, effort {_fmt(r.arm.get('effort'))}, sampling {_fmt(r.arm.get('sampling'))}"),
             ""]
    if s:
        method = "Wilson" if s.get("interval") == "wilson" else "task bootstrap"
        lines += [(f"**Score: {s['valid_only']:.1%}** of scored trials (95% interval {s['ci95'][0]:.1%}–{s['ci95'][1]:.1%}, "
                  f"{method}); {s['all_attempts']:.1%} counting every trial without a reward as 0, as Harbor's job mean does.")]
        if "without_broken_tasks" in s:
            w = s["without_broken_tasks"]
            lines += [(f"Without the {len(w['tasks_left_out'])} task(s) whose verifier is known to be broken: "
                       f"{w['valid_only']:.1%} ({w['all_attempts']:.1%} counting infrastructure failures as 0).")]
        lines += [""]
    tp = r.task_problems
    problems = [f"{d['task'].rsplit('/', 1)[-1]} ({d['kind']})" for d in tp.get("documented", [])]
    problems += [f"{d['task'].rsplit('/', 1)[-1]} (reference solution failed on {d['sandbox']})"
                 for d in tp.get("reference_solution_failed", [])]
    rows = [
        ("Benchmark", (f"{_fmt(r.benchmark['benchmark'])} {_fmt(r.benchmark['version'])}, {r.benchmark['tasks']} tasks, "
                      f"dataset {_fmt(r.benchmark['dataset'])} @ {_fmt(r.benchmark['dataset_ref'])[:23]}")),
        ("Host", (f"{_fmt(r.endpoint.get('id') or r.arm.get('endpoint_id'))}; base URL {_fmt(r.endpoint.get('base_url'))}; "
                 f"maker's own API: {_fmt(r.endpoint.get('reference_api'))}")),
        ("Quantization", _fmt(r.endpoint.get("quantization"))),
        ("Price in force (USD per M tokens)", _fmt(r.endpoint.get("prices_usd_per_million"))),
        ("Harness", (f"Harbor {_fmt(r.harness['harbor_version'])}, agent version {_fmt(r.harness['agent_version'])}, "
                    f"sandbox {_fmt(r.harness['sandbox'])}")),
        ("Trials", (f"{r.counts['trials']} finished, {r.counts['scored']} scored, {r.counts['passed']} passed, "
                   f"{r.counts['seeds']} seed(s)")),
        ("Not the model's fault (left out of the score)", _fmt({k: v for k, v in r.failures.items()
                                                                if k in ("sandbox_failed", "model_provider_failed", "harbor_failed",
                                                                         "unclassified", "cancelled")}) or "none"),
        ("Model-side failures (scored)", _fmt({k: v for k, v in r.failures.items()
                                               if k in ("agent_exhausted_budget", "agent_refused_task")}) or "none"),
        ("Task problems (same for every agent)", "; ".join(problems) if problems else "none known"),
        ("Seeds disagree on", f"{s['share_tasks_seeds_disagree']:.0%} of tasks" if "share_tasks_seeds_disagree" in s else "-"),
        ("Cost", (f"${r.usage['cost_total_usd']:.2f} total, ${_fmt(r.usage['cost_mean_usd'])} per trial, "
                 f"${_fmt(r.usage['cost_per_solved_task_usd'])} per solved task (source: {_fmt(r.usage['cost_source'])})")),
        ("Tokens per trial", (f"{r.usage['input_tokens_mean']:,.0f} in ({r.usage['cached_share']:.0%} cached), "
                             f"{r.usage['output_tokens_mean']:,.0f} out, {r.usage['turns_mean']:.1f} turns")),
        ("Conformance", _fmt(r.conformance) if r.conformance else "not run"),
        ("When", f"{_when(r.harness['first_trial'])} to {_when(r.harness['last_trial'])}"),
    ]
    lines += ["| Item | Value |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
    if r.notes:
        lines += [""] + [f"- {n}" for n in r.notes]
    lines += ["", (f"Receipt id `{r.receipt_id}` = SHA-256 of the {r.counts['trials']} trial rows above "
                  f"(columns: {', '.join(HASH_COLUMNS[:6])}, …). Generated {r.generated_at}.")]
    return "\n".join(lines) + "\n"
