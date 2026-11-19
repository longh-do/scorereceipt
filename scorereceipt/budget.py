"""Money: estimate a matrix before launch, meter spend while it runs, and enforce a hard cap.

    from scorereceipt.budget import TokenProfile, estimate, measured_profiles, CostMeter, check_cap

    est = estimate(cells, registry, TokenProfile(input_tokens=90_000, output_tokens=10_000, cached_share=0.85))
    meter = CostMeter("results/my-experiment/jobs")
    check_cap(meter.spend(), cap_usd=170)          # raises BudgetExceeded at or above the cap

Where the numbers come from:

* A trial's cost is Harbor's ``agent_result.cost_usd`` (LiteLLM's per-call price) once the trial has ended, or the
  trajectory's ``final_metrics.total_cost_usd`` while it runs. Harbor rewrites a running trajectory only after a
  reply that parsed, so a run of unparseable replies is invisible until the trial ends: ``scorereceipt.run`` watches
  for that separately, and ``scorereceipt.agents.guarded`` stops such trials.
* LiteLLM prices every call from its token counts. Anthropic does not bill a request that is refused before any
  output in the ``cyber`` or ``general_harms`` category, so a refusal loop makes the meter read high. A signed
  correction in USD can be put in an ``ADJUST_USD`` file (first line) next to the jobs folder or passed in.
* ``estimate`` prices a token profile through ``Endpoint.cost_usd``: the cached share of the input at the cache-read
  rate, the rest at the cache-write rate when the endpoint has one (an agent with prompt caching writes each new
  turn to the cache) and at the plain input rate otherwise.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from pydantic import BaseModel, Field

if TYPE_CHECKING:  # pragma: no cover
    from scorereceipt.endpoints import Endpoint, EndpointRegistry
    from scorereceipt.matrix import Cell

ADJUST_FILE = "ADJUST_USD"


class BudgetExceeded(RuntimeError):
    """Spend reached the cap."""


class TokenProfile(BaseModel):
    """Mean tokens per trial. ``input_tokens`` includes cached tokens (Harbor's convention)."""

    input_tokens: float = Field(ge=0)
    output_tokens: float = Field(ge=0)
    cached_share: float = Field(default=0.0, ge=0, le=1)
    n_trials: int | None = Field(default=None, description="trials the profile was measured on, if measured")
    source: str | None = None


class Estimate(BaseModel):
    n_trials: int
    cost_usd: float
    by_endpoint: dict[str, float]
    missing_prices: list[str] = Field(default_factory=list, description="endpoints with no price or no profile")


def trial_cost(endpoint: Endpoint, profile: TokenProfile) -> float | None:
    """Expected cost of one trial on ``endpoint`` with the given token profile; None without prices."""
    if endpoint.prices is None:
        return None
    cached = profile.input_tokens * profile.cached_share
    uncached = profile.input_tokens - cached
    writes = uncached if endpoint.prices.cache_write is not None else 0.0
    return endpoint.cost_usd(input_tokens=round(profile.input_tokens), output_tokens=round(profile.output_tokens),
                             cached_tokens=round(cached), cache_write_tokens=round(writes))


def estimate(cells: Iterable[Cell], registry: EndpointRegistry,
             profile: TokenProfile | Mapping[str, TokenProfile]) -> Estimate:
    """Cost of running every task of every cell once. ``profile`` is one profile or one per endpoint id."""
    n = 0
    total = 0.0
    by: dict[str, float] = {}
    missing: set[str] = set()
    for cell in cells:
        k = len(cell.tasks)
        n += k
        prof = profile.get(cell.endpoint_id) if isinstance(profile, Mapping) else profile
        ep = registry.get(cell.endpoint_id)
        cost = trial_cost(ep, prof) if (ep is not None and prof is not None) else None
        if cost is None:
            missing.add(cell.endpoint_id)
            continue
        by[cell.endpoint_id] = by.get(cell.endpoint_id, 0.0) + k * cost
        total += k * cost
    return Estimate(n_trials=n, cost_usd=total, by_endpoint=by, missing_prices=sorted(missing))


def measured_profiles(trials: pd.DataFrame, by: str = "endpoint_id", max_empty_replies: int = 2) -> dict[str, TokenProfile]:
    """Token profiles measured from a trial table: means over scored trials that have token counts.

    Refusals are left out (``failure_cause == "agent_refused_task"``, or more than ``max_empty_replies`` replies with
    no text): a refusal loop can send a thousand near-identical prompts and would swamp the mean.
    """
    t = trials[trials["scored"] & trials["input_tokens"].notna()].copy()
    if "failure_cause" in t.columns:
        t = t[t["failure_cause"].fillna("") != "agent_refused_task"]
    if "n_empty_replies" in t.columns:
        t = t[t["n_empty_replies"].fillna(0) <= max_empty_replies]
    if by == "endpoint_id" and {"provider", "model"} <= set(t.columns):
        # trials collected without a registry have no endpoint id; registry ids are "<provider>/<model>"
        fallback = t["provider"].astype("string") + "/" + t["model"].astype("string")
        t["endpoint_id"] = t["endpoint_id"].astype("string").fillna(fallback)
    out: dict[str, TokenProfile] = {}
    for key, g in t.groupby(by, dropna=True):
        inp = float(g["input_tokens"].astype(float).sum())
        cached = float(g["cached_tokens"].fillna(0).astype(float).sum())
        out[str(key)] = TokenProfile(input_tokens=float(g["input_tokens"].astype(float).mean()),
                                     output_tokens=float(g["output_tokens"].fillna(0).astype(float).mean()),
                                     cached_share=(cached / inp) if inp else 0.0, n_trials=len(g),
                                     source=f"measured from {len(g)} scored trials")
    return out


class CostMeter:
    """Live model spend of every trial folder below ``root`` (a jobs folder, or any folder above it)."""

    def __init__(self, root: Path | str, adjustment_usd: float | None = None, adjust_file: Path | str | None = None):
        self.root = Path(root)
        self._fixed_adjustment = adjustment_usd
        self._adjust_file = Path(adjust_file) if adjust_file else None
        self._finished: dict[Path, tuple[float, float]] = {}  # result.json -> (mtime, cost)

    def adjustment(self) -> float:
        if self._fixed_adjustment is not None:
            return self._fixed_adjustment
        for f in [self._adjust_file] if self._adjust_file else [self.root / ADJUST_FILE, self.root.parent / "queue" / ADJUST_FILE]:
            try:
                return float(f.read_text().splitlines()[0].strip())
            except (OSError, ValueError, IndexError):
                continue
        return 0.0

    def trial_cost(self, trial_dir: Path) -> float:
        rj = trial_dir / "result.json"
        if rj.is_file():
            mtime = rj.stat().st_mtime
            hit = self._finished.get(rj)
            if hit and hit[0] == mtime:
                return hit[1]
            try:
                d = json.loads(rj.read_text())
            except (OSError, json.JSONDecodeError):
                return 0.0
            cost = (d.get("agent_result") or {}).get("cost_usd")
            if cost is None and d.get("step_results"):
                cost = sum((s.get("agent_result") or {}).get("cost_usd") or 0.0 for s in d["step_results"])
            value = float(cost or 0.0)
            self._finished[rj] = (mtime, value)
            return value
        traj = trial_dir / "agent" / "trajectory.json"
        if traj.is_file():
            try:
                return float((json.loads(traj.read_text()).get("final_metrics") or {}).get("total_cost_usd") or 0.0)
            except (OSError, json.JSONDecodeError, ValueError, TypeError):
                return 0.0
        return 0.0

    def _trial_dirs(self) -> Iterable[tuple[str, Path]]:
        if not self.root.is_dir():
            return
        for cfg in self.root.rglob("config.json"):
            trial = cfg.parent
            looks_like_trial = (trial / "trial.log").exists() or (trial / "agent").is_dir() or (trial / "result.json").exists()
            if looks_like_trial and (trial.parent / "config.json").exists():  # a trial sits inside a job folder
                yield trial.parent.name, trial

    def by_job(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for job, trial in self._trial_dirs():
            out[job] = out.get(job, 0.0) + self.trial_cost(trial)
        return out

    def spend(self) -> float:
        return self.adjustment() + sum(self.by_job().values())


def check_cap(spend: float, cap_usd: float | None) -> None:
    """Raise ``BudgetExceeded`` when ``spend`` is at or above ``cap_usd``; no cap when ``cap_usd`` is None."""
    if cap_usd is not None and spend >= cap_usd:
        raise BudgetExceeded(f"spend ${spend:.2f} reached the cap ${cap_usd:.2f}")
