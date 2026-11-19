"""Run a matrix: one lane per sandbox provider, jobs within a lane in order, under a hard spend cap.

    from scorereceipt.run import run_matrix
    summary = run_matrix("matrices/H0_core.yaml", dry_run=True)    # what would run, and the estimate

or ``scorereceipt run matrices/H0_core.yaml [--dry-run]``.

For each cell (one Harbor job) a lane does:

    finished already        -> skip
    job folder exists       -> ``harbor job resume -p <folder>`` (finished trials are kept)
    otherwise               -> ``harbor run -c <config> --yes``

While a job runs the lane checks, in this order:

1. **Circuit breaker** (every 15 s): any trial result or log in the job showing an organization-disabled,
   authentication, permission or exhausted-credit error; the last 3 finished trials all ending on a provider error
   that a retry cannot fix; or ``refusal_limit`` trials (default 5) ended by the refusal guard. It interrupts the
   job and writes ``<queue>/STOP``, which stops every lane. (On 2026-11-12 lanes kept starting trials for four hours
   against a disabled organization, after about 1,000 declined requests; this is the fix.)
2. **Spend cap** (every ``poll_s``): ``CostMeter.spend()`` at or above the cap interrupts the job and ends the lane.
3. **Reply loop**: a running trial whose log shows ``loop_threshold`` (60) unparseable replies in a row. A backstop:
   the guarded agent ends such a trial itself after 25, without stopping the job.
4. **Stop files**: ``<queue>/KILL`` interrupts now; ``<queue>/STOP`` or ``<queue>/<lane>.STOP`` ends the lane
   after the current job.

Interrupting sends SIGINT to the job's process group (Harbor cancels its trials cleanly), then SIGTERM after
10 minutes. Job configs carry resolved headers: they are written with mode 0600 under ``configs/``. The collector
sidecar (``scorereceipt.json``) is written into the job folder as soon as Harbor creates it.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from scorereceipt.budget import CostMeter, TokenProfile, estimate
from scorereceipt.endpoints import EndpointRegistry, check_environment, load_endpoints
from scorereceipt.matrix import Cell, Matrix, expand, load_benchmarks, load_matrix
from scorereceipt.paths import ExperimentDirs, experiment_dirs

JobState = Literal["new", "partial", "done"]

HARD_STOP_TEXT = ("organization has been disabled", "organization_on_hold", "AuthenticationError",
                  "PermissionDeniedError", "invalid x-api-key", "authentication_error", "permission_error",
                  "credit balance is too low", "insufficient_quota")
# Texts that stop the run when they appear in a running trial's log (no result yet): the account itself is refused.
LOG_STOP_TEXT = ("organization has been disabled", "organization_on_hold", "credit balance is too low",
                 "insufficient_quota")
REFUSAL_EXCEPTION = "AgentSafetyRefusalError"  # raised by agents/guarded.py when the model declines the task
DEFAULT_REFUSAL_LIMIT = 5
NON_RETRYABLE_PROVIDER = frozenset({"BadRequestError", "UnprocessableEntityError", "UnsupportedParamsError",
                                    "AuthenticationError", "PermissionDeniedError", "NotFoundError",
                                    "ModelNotFoundError", "AgentAuthenticationError"})


class JobOutcome(BaseModel):
    job: str
    lane: str
    state_before: JobState
    outcome: str  # "skipped (done)", "exit 0", "interrupted: <why>", "missing config", "dry run"
    exit_code: int | None = None
    spend_after: float | None = None
    stopped_lane: bool = False


class RunSummary(BaseModel):
    matrix: str
    cells: int
    trials: int
    estimate_usd: float | None = None
    refused: str | None = None  # why nothing started
    outcomes: list[JobOutcome] = Field(default_factory=list)


def harbor_executable() -> str:
    """HARBOR_BIN, else ``harbor`` next to this Python, else ``harbor`` on PATH."""
    env = os.environ.get("HARBOR_BIN")
    if env:
        return env
    local = Path(sys.executable).with_name("harbor")
    if local.exists():
        return str(local)
    found = shutil.which("harbor")
    if not found:
        raise FileNotFoundError("no harbor executable: set HARBOR_BIN")
    return found


def job_state(job_dir: Path) -> JobState:
    """'new' (no Harbor config yet), 'done' (Harbor's result says every trial ended) or 'partial'."""
    if not (job_dir / "config.json").exists():
        return "new"
    rj = job_dir / "result.json"
    if not rj.exists():
        return "partial"
    try:
        r = json.loads(rj.read_text())
    except (OSError, json.JSONDecodeError):
        return "partial"
    s = r.get("stats") or {}
    ended = (s.get("n_completed_trials") or 0) + (s.get("n_errored_trials") or 0)
    if r.get("finished_at") and ended >= (r.get("n_total_trials") or 0) and not s.get("n_running_trials") \
            and not s.get("n_pending_trials"):
        return "done"
    return "partial"


def provider_breaker(job_dir: Path, streak_limit: int = 3,
                     refusal_limit: int | None = DEFAULT_REFUSAL_LIMIT) -> str | None:
    """Reason to stop every lane at once, or None. See the module docstring, check 1."""
    if not job_dir.is_dir():
        return None
    ended: list[tuple[str, str | None]] = []
    refused: list[str] = []
    for trial in job_dir.iterdir():
        if not trial.is_dir():
            continue
        rj = trial / "result.json"
        if rj.exists():
            try:
                r = json.loads(rj.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            e = r.get("exception_info") or {}
            msg = f"{e.get('exception_type') or ''} {e.get('exception_message') or ''}"
            if any(t in msg for t in HARD_STOP_TEXT):
                return f"provider refuses the account ({trial.name}): {msg[:160]}"
            ended.append((r.get("finished_at") or "", e.get("exception_type")))
            if e.get("exception_type") == REFUSAL_EXCEPTION:
                refused.append(trial.name)
        elif (trial / "trial.log").exists():
            try:
                tail = (trial / "trial.log").read_text(errors="replace")[-20_000:]
            except OSError:
                continue
            if any(t in tail for t in LOG_STOP_TEXT):
                return f"provider refuses the account ({trial.name}, trial log)"
    if refusal_limit is not None and len(refused) >= refusal_limit:
        return f"{len(refused)} trials ended because the model declined the task ({', '.join(sorted(refused)[:5])})"
    ended.sort()
    last = [t for _, t in ended[-streak_limit:]]
    if len(last) == streak_limit and all(t in NON_RETRYABLE_PROVIDER for t in last):
        return f"{streak_limit} trials in a row ended on {last[-1]}"
    return None


def looping_trials(job_dir: Path, threshold: int = 60) -> list[str]:
    """Running trials whose log shows ``threshold`` unparseable replies since the last command it sent."""
    out: list[str] = []
    if not job_dir.is_dir():
        return out
    for trial in job_dir.iterdir():
        log = trial / "trial.log"
        if trial.is_dir() and not (trial / "result.json").exists() and log.exists():
            try:
                tail = log.read_text(errors="replace")[-200_000:]
            except OSError:
                continue
            streak = tail.rsplit("Sending keys", 1)[-1].count("No valid JSON object found")
            if streak >= threshold:
                out.append(f"{trial.name} ({streak} unparseable replies in a row)")
    return out


def write_job_files(cell: Cell, dirs: ExperimentDirs, registry: EndpointRegistry,
                    env: Mapping[str, str] | None = None) -> Path:
    """Write ``configs/<job>.json`` (mode 0600: it holds resolved headers) and return its path."""
    dirs.configs.mkdir(parents=True, exist_ok=True)
    path = dirs.configs / f"{cell.job_name}.json"
    cfg = cell.job_config(registry, dirs.jobs, env=env)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(cfg, fh, indent=2)
    os.chmod(path, 0o600)
    return path


def write_sidecar(cell: Cell, job_dir: Path, registry: EndpointRegistry | None = None) -> None:
    if job_dir.is_dir():
        (job_dir / "scorereceipt.json").write_text(json.dumps(cell.sidecar(registry), indent=1))


def _log(dirs: ExperimentDirs, lane: str, msg: str) -> None:
    line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} [{lane}] {msg}"
    print(line, flush=True)
    dirs.logs.mkdir(parents=True, exist_ok=True)
    with open(dirs.logs / f"lane-{lane}.log", "a") as fh:
        fh.write(line + "\n")


def _interrupt(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=600)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
    except ProcessLookupError:
        pass


def run_lane(cells: Sequence[Cell], dirs: ExperimentDirs, registry: EndpointRegistry, *, lane: str,
             cap_usd: float | None, meter: CostMeter, harbor_bin: str | None = None, poll_s: float = 45,
             breaker_s: float = 15, tick_s: float = 5, loop_threshold: int = 60, dry_run: bool = False,
             env: Mapping[str, str] | None = None) -> list[JobOutcome]:
    """Run ``cells`` one after another. Returns one outcome per cell that was looked at."""
    outcomes: list[JobOutcome] = []
    harbor = harbor_bin or (None if dry_run else harbor_executable())
    for cell in cells:
        job_dir = dirs.jobs / cell.job_name
        state = job_state(job_dir)
        if (dirs.queue / "STOP").exists() or (dirs.queue / f"{lane}.STOP").exists() or (dirs.queue / "KILL").exists():
            _log(dirs, lane, "stop file found; lane ends")
            break
        if state == "done":
            outcomes.append(JobOutcome(job=cell.job_name, lane=lane, state_before=state, outcome="skipped (done)"))
            continue
        spend = meter.spend()
        if cap_usd is not None and spend >= cap_usd:
            _log(dirs, lane, f"cap reached before {cell.job_name} (${spend:.2f}); lane ends")
            outcomes.append(JobOutcome(job=cell.job_name, lane=lane, state_before=state,
                                       outcome="cap reached", spend_after=spend, stopped_lane=True))
            break
        if dry_run:
            outcomes.append(JobOutcome(job=cell.job_name, lane=lane, state_before=state, outcome="dry run"))
            continue
        cfg = write_job_files(cell, dirs, registry, env=env)
        cmd = [harbor, "run", "-c", str(cfg), "--yes"] if state == "new" else [harbor, "job", "resume", "-p", str(job_dir)]
        _log(dirs, lane, f"start {cell.job_name} ({state})")
        stopped = None
        with open(dirs.logs / f"{cell.job_name}.log", "a") as out:
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=str(dirs.root),
                                    start_new_session=True, env=dict(env) if env is not None else None)
            last_poll = last_breaker = 0.0
            sidecar_done = False
            while proc.poll() is None:
                time.sleep(tick_s)
                if not sidecar_done and (job_dir / "config.json").exists():
                    write_sidecar(cell, job_dir, registry)
                    sidecar_done = True
                now = time.time()
                if now - last_breaker >= breaker_s:
                    last_breaker = now
                    why = provider_breaker(job_dir)
                    if why:
                        (dirs.queue / "STOP").write_text(f"{datetime.now().isoformat()} circuit breaker: {why}\n")
                        stopped = f"circuit breaker: {why}"
                if not stopped and now - last_poll >= poll_s:
                    last_poll = now
                    spend = meter.spend()
                    loops = looping_trials(job_dir, loop_threshold)
                    if cap_usd is not None and spend >= cap_usd:
                        stopped = f"cap reached (${spend:.2f} >= ${cap_usd:.2f})"
                    elif loops:
                        stopped = f"reply loop: {'; '.join(loops)}"
                if not stopped and (dirs.queue / "KILL").exists():
                    stopped = "KILL file"
                if stopped:
                    _log(dirs, lane, f"interrupting {cell.job_name}: {stopped}")
                    _interrupt(proc)
                    break
        write_sidecar(cell, job_dir, registry)
        spend = meter.spend()
        if stopped:
            outcomes.append(JobOutcome(job=cell.job_name, lane=lane, state_before=state, outcome=f"interrupted: {stopped}",
                                       exit_code=proc.returncode, spend_after=spend, stopped_lane=True))
            _log(dirs, lane, f"lane ends after {cell.job_name}; spend ${spend:.2f}")
            break
        outcomes.append(JobOutcome(job=cell.job_name, lane=lane, state_before=state, outcome=f"exit {proc.returncode}",
                                   exit_code=proc.returncode, spend_after=spend))
        _log(dirs, lane, f"done {cell.job_name}: exit {proc.returncode}, {job_state(job_dir)}; spend ${spend:.2f}")
    return outcomes


def run_matrix(matrix: Matrix | Path | str, *, experiment: str | None = None, dry_run: bool = False,
               profile: TokenProfile | Mapping[str, TokenProfile] | None = None,
               env: Mapping[str, str] | None = None, root: Path | None = None,
               registry: EndpointRegistry | None = None, harbor_bin: str | None = None,
               poll_s: float = 45) -> RunSummary:
    """Expand a matrix and run one lane per sandbox provider in parallel threads."""
    m = matrix if isinstance(matrix, Matrix) else load_matrix(matrix)
    registry = registry or load_endpoints()
    cells = expand(m, load_benchmarks(), registry)
    n_trials = sum(len(c.tasks) for c in cells)
    summary = RunSummary(matrix=m.name, cells=len(cells), trials=n_trials)
    if profile is not None:
        est = estimate(cells, registry, profile)
        summary.estimate_usd = est.cost_usd
        if m.cap_usd is not None and est.cost_usd > m.cap_usd:
            summary.refused = f"estimate ${est.cost_usd:.2f} is above the cap ${m.cap_usd:.2f}"
            return summary
    problems = check_environment(env)
    if problems and not dry_run:
        summary.refused = "; ".join(problems)
        return summary
    dirs = experiment_dirs(m.thread, experiment or m.name, root=root, create=True)
    meter = CostMeter(dirs.jobs, adjust_file=dirs.queue / "ADJUST_USD")
    lanes: dict[str, list[Cell]] = {}
    for c in cells:
        lanes.setdefault(c.sandbox, []).append(c)
    results: dict[str, list[JobOutcome]] = {}

    def work(name: str, lane_cells: list[Cell]) -> None:
        results[name] = run_lane(lane_cells, dirs, registry, lane=name, cap_usd=m.cap_usd, meter=meter,
                                 harbor_bin=harbor_bin, poll_s=poll_s, dry_run=dry_run, env=env)

    threads = [threading.Thread(target=work, args=(name, lc), daemon=False) for name, lc in lanes.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    summary.outcomes = [o for name in lanes for o in results.get(name, [])]
    return summary
