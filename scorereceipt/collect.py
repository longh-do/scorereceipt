"""Collect Harbor job directories into the trial table (``trials.parquet``).

    from scorereceipt.collect import collect, write_parquet
    df = collect("results")      # every Harbor job below this folder
    write_parquet(df, "results/trials.parquet")

or from the shell: ``scorereceipt collect results -o results/trials.parquet``.

What counts as a job directory: a folder holding Harbor's ``config.json`` and at least one trial folder
(a sub-folder with its own ``config.json``). Trials that are still running are included with
``outcome == "running"`` unless ``include_running=False``.

Facts Harbor does not know (which paper a job belongs to, whether the tasks are twins, the registry endpoint,
the seed label) come from an optional sidecar file ``scorereceipt.json`` placed in the job folder or in any
parent folder up to the collection root; nearer files win. Recognised keys::

    {"paper": "my-study", "task_variant": "twin", "endpoint_id": "fireworks/kimi-k3",
     "quantization": "fp8", "seed": 2, "benchmark": "terminal-bench", "benchmark_version": "2.1",
     "notes": "free text"}

Threads that run Harbor directly (before the runner exists) only need to drop such a file next to their jobs.
"""
from __future__ import annotations

import json
import re
import statistics
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scorereceipt.schema import CELL_KEYS, COLUMNS, TrialRecord, arrow_schema

SIDECAR = "scorereceipt.json"
LEGACY_SIDECAR = "agentaudit.json"  # the old name; read first, so the new file wins in the same folder

# Harbor 0.25.0, harbor/models/trial/error_policy.py: exception type -> who ended the trial.
# Kept as data here so stored results classify the same way without importing Harbor.
_CAUSE_BY_EXCEPTION: dict[str, str] = {}
for _cause, _names in {
    "sandbox_failed": (
        "EnvironmentStartTimeoutError SandboxBuildFailedError AgentSetupTimeoutError HealthcheckError "
        "SandboxLikelyOutOfMemoryError MemoryLimitExceededError SSHAccessError GKEExecStreamClosedError "
        "GKEPodNotFoundError RuntimeRequestError AddTestsDirError DownloadVerifierDirError"
    ),
    "model_provider_failed": (
        "ApiError ApiRateLimitError ApiInternalServerError ApiOverloadedError ApiConnectionClosedError "
        "ApiResponseStalledError UnknownApiError NetworkConnectionError ApiConnectionError ApiUsageLimitError "
        "RateLimitError InternalServerError ServiceUnavailableError APIConnectionError APIError Timeout "
        "BadRequestError UnprocessableEntityError UnsupportedParamsError APIResponseValidationError "
        "BudgetExceededError AgentAuthenticationError ModelNotFoundError ApiProviderResourceNotFoundError "
        "AuthenticationError PermissionDeniedError NotFoundError"
    ),
    "harbor_failed": "ServiceOperationsUnsupportedError VercelScopeError DspyImportError MissingExtraError RegradeError",
    "unclassified": "NonZeroAgentExitCodeError",
    "agent_exhausted_budget": (
        "AgentTimeoutError ContextWindowExceededError OutputTokenExceededError ContextLengthExceededError "
        "OutputLengthExceededError AgentReplyLoopError"  # the last one: agents/guarded.py
    ),
    "agent_refused_task": "AgentSafetyRefusalError ContentPolicyViolationError",
    "verifier_failed": "VerifierTimeoutError RewardFileNotFoundError RewardFileEmptyError VerifierOutputParseError",
    "cancelled": "CancelledError",
}.items():
    for _n in _names.split():
        _CAUSE_BY_EXCEPTION[_n] = _cause

AGENT_CAUSES = frozenset({"agent_exhausted_budget", "agent_refused_task"})
INFRA_CAUSES = frozenset({"sandbox_failed", "model_provider_failed", "harbor_failed", "unclassified", "cancelled"})

# registry dataset name -> (benchmark, version). registry/benchmarks.yaml extends this at runtime.
KNOWN_DATASETS: dict[str, tuple[str, str]] = {
    "terminal-bench/terminal-bench-2-1": ("terminal-bench", "2.1"),
    "terminal-bench/terminal-bench-2": ("terminal-bench", "2.0"),
    "terminal-bench": ("terminal-bench", "2.0"),  # legacy registry name, version given separately
}

_SAMPLING_KEYS = ("temperature", "top_p", "top_k", "max_thinking_tokens", "seed")
_HTTP_ERROR_RE = re.compile(
    r"(RateLimitError|InternalServerError|ServiceUnavailableError|APIConnectionError|APIError|Timeout|"
    r"overloaded_error|rate_limit_error|api_error)\b"
)


# Exceptions Harbor's table does not know, recognised by their message. E2B's SDK raises RateLimitException when the
# account's concurrent-sandbox limit is reached (seen 2026-11-18): the sandbox never started, so it is not the model's.
_CAUSE_BY_MESSAGE: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"concurrent (?:e2b )?sandboxes|sandbox (?:quota|limit)", re.IGNORECASE), "sandbox_failed"),
)


# Known exceptions that Harbor's table files under the wrong cause, recognised by type and message. The guarded
# agent's per-trial cost ceiling (agents/guarded.py) raises an exception named BudgetExceededError so that Harbor's
# retry policy skips it, and Harbor's table files that name under provider failures. A trial stopped by the ceiling
# spent its budget, like one that ran out of time: a scored, model-side failure, not an infrastructure one.
_OVERRIDES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("BudgetExceededError", re.compile(r"trial model cost \$[\d.]+ passed the ceiling"), "agent_exhausted_budget"),
)


def failure_cause(exception_type: str | None, message: str | None = None) -> str | None:
    """Harbor's failure cause for an exception type name; unknown types are 'unclassified'.

    The message can refine it: for the guarded agent's own cost ceiling (``_OVERRIDES``), and for a type Harbor does
    not know (``_CAUSE_BY_MESSAGE``).
    """
    if not exception_type:
        return None
    if message:
        for name, pattern, cause in _OVERRIDES:
            if exception_type == name and pattern.search(message):
                return cause
    cause = _CAUSE_BY_EXCEPTION.get(exception_type, "unclassified")
    if cause == "unclassified" and message:
        for pattern, by_message in _CAUSE_BY_MESSAGE:
            if pattern.search(message):
                return by_message
    return cause


@dataclass
class JobInfo:
    path: Path
    config: dict[str, Any]
    harbor_version: str | None
    sidecar: dict[str, Any] = field(default_factory=dict)
    thread: str | None = None


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.astimezone()


def _span(block: dict[str, Any] | None) -> float | None:
    if not block:
        return None
    a, b = _ts(block.get("started_at")), _ts(block.get("finished_at"))
    return (b - a).total_seconds() if a and b else None


def is_job_dir(path: Path) -> bool:
    if not (path / "config.json").is_file():
        return False
    return any((c / "config.json").is_file() for c in path.iterdir() if c.is_dir())


def find_job_dirs(root: Path | str) -> list[Path]:
    """Every Harbor job directory at or below ``root`` (jobs are not nested inside jobs)."""
    root = Path(root)
    found: list[Path] = []

    def walk(p: Path) -> None:
        if is_job_dir(p):
            found.append(p)
            return
        for c in sorted(p.iterdir()):
            if c.is_dir() and not c.name.startswith(".") and c.name not in ("__pycache__", ".venv", "node_modules"):
                walk(c)

    if root.is_dir():
        walk(root)
    return found


def load_sidecar(job_dir: Path, root: Path) -> dict[str, Any]:
    """Merge ``scorereceipt.json`` (or old ``agentaudit.json``) files from the root down to the job folder.

    Nearer folders win; in one folder ``scorereceipt.json`` wins over ``agentaudit.json``.
    """
    job_dir, root = job_dir.resolve(), root.resolve()
    chain = [job_dir]
    for parent in job_dir.parents:
        chain.append(parent)
        if parent == root:
            break
    merged: dict[str, Any] = {}
    for folder in reversed(chain):
        for name in (LEGACY_SIDECAR, SIDECAR):
            data = _read_json(folder / name)
            if data:
                merged.update(data)
    return merged


def _thread_from_path(path: Path) -> str | None:
    parts = path.resolve().parts
    for i, part in enumerate(parts):
        if part == "results" and i + 1 < len(parts) and re.fullmatch(r"T\d{2}", parts[i + 1]):
            return parts[i + 1]
    return None


def load_job(job_dir: Path, root: Path | None = None) -> JobInfo:
    job_dir = Path(job_dir)
    config = _read_json(job_dir / "config.json") or {}
    lock = _read_json(job_dir / "lock.json") or {}
    sidecar = load_sidecar(job_dir, Path(root) if root else job_dir)
    return JobInfo(
        path=job_dir,
        config=config,
        harbor_version=(lock.get("harbor") or {}).get("version"),
        sidecar=sidecar,
        thread=sidecar.get("thread") or _thread_from_path(job_dir),
    )


def _trajectory_stats(path: Path) -> dict[str, Any]:
    """Turns, tool calls, parse problems and cost-so-far from an ATIF trajectory (terminus-2 and others)."""
    data = _read_json(path)
    if not data:
        return {}
    steps = [s for s in data.get("steps", []) if s.get("source") == "agent"]
    n_tool = n_err = n_warn = n_empty = 0
    for s in steps:
        n_tool += len(s.get("tool_calls") or [])
        if not (s.get("message") or "").strip() and not s.get("tool_calls"):
            n_empty += 1
        obs = json.dumps(s.get("observation") or "")
        n_err += obs.count("Previous response had parsing errors")
        n_warn += obs.count("Previous response had warnings")
    fm = data.get("final_metrics") or {}
    return {
        "n_turns": len(steps),
        "n_tool_calls": n_tool,
        "n_tool_parse_errors": n_err,
        "n_parse_warnings": n_warn,
        "n_empty_replies": n_empty,
        "input_tokens": fm.get("total_prompt_tokens"),
        "output_tokens": fm.get("total_completion_tokens"),
        "cached_tokens": fm.get("total_cached_tokens"),
        "cost_usd": fm.get("total_cost_usd"),
    }


def _http_errors(trial_dir: Path, exception: dict[str, Any] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    log = trial_dir / "trial.log"
    if log.is_file():
        try:
            for m in _HTTP_ERROR_RE.finditer(log.read_text(errors="replace")):
                counts[m.group(1)] = counts.get(m.group(1), 0) + 1
        except OSError:
            pass
    for name, n in sorted(counts.items()):
        out.append({"type": name, "count": n, "where": "trial.log"})
    if exception and failure_cause(exception.get("exception_type")) == "model_provider_failed":
        out.append({"type": exception.get("exception_type"), "message": (exception.get("exception_message") or "")[:300],
                    "where": "exception"})
    return out


def _benchmark(dataset: str | None, task_name: str, sidecar: dict[str, Any], version_hint: str | None) -> tuple[str, str | None]:
    if sidecar.get("benchmark"):
        return sidecar["benchmark"], sidecar.get("benchmark_version")
    if dataset in KNOWN_DATASETS:
        bench, version = KNOWN_DATASETS[dataset]
        return bench, sidecar.get("benchmark_version") or (version_hint if dataset == "terminal-bench" and version_hint else version)
    if dataset:
        return dataset, sidecar.get("benchmark_version") or version_hint
    return task_name.split("/")[0] if "/" in task_name else "unknown", sidecar.get("benchmark_version")


def collect_trial(trial_dir: Path, job: JobInfo, registry: Any | None = None) -> TrialRecord | None:
    """Build one record from a trial folder; returns None if the folder is not a trial."""
    trial_dir = Path(trial_dir)
    cfg = _read_json(trial_dir / "config.json")
    if cfg is None:
        return None
    res = _read_json(trial_dir / "result.json")
    side = job.sidecar
    agent_cfg = cfg.get("agent") or {}
    env_cfg = cfg.get("environment") or {}
    task_cfg = cfg.get("task") or {}
    kwargs = agent_cfg.get("kwargs") or {}

    task_name = (res or {}).get("task_name") or task_cfg.get("name") or (task_cfg.get("path") or trial_dir.name.split("__")[0])
    dataset = (res or {}).get("source") or task_cfg.get("source")
    dataset_ref = None
    version_hint = None
    for ds in job.config.get("datasets") or []:
        if ds.get("name") == dataset or len(job.config.get("datasets") or []) == 1:
            dataset_ref = ds.get("ref") or ds.get("version")
            version_hint = ds.get("version")
    benchmark, benchmark_version = _benchmark(dataset, str(task_name), side, version_hint)

    agent_info = (res or {}).get("agent_info") or {}
    model_info = agent_info.get("model_info") or {}
    model_name = agent_cfg.get("model_name")
    provider = model_info.get("provider")
    model = model_info.get("name")
    if model is None and model_name:
        provider, _, model = model_name.rpartition("/") if "/" in model_name else (None, None, model_name)
        provider = provider or None
    # Harbor omits the agent block when the agent is its default, the oracle (reference solution).
    agent = agent_info.get("name") or agent_cfg.get("name") or agent_cfg.get("import_path") or "oracle"

    sampling = {k: kwargs[k] for k in _SAMPLING_KEYS if kwargs.get(k) is not None}
    traj_path = trial_dir / "agent" / "trajectory.json"
    traj = _trajectory_stats(traj_path) if traj_path.is_file() else {}

    rec: dict[str, Any] = {
        "trial_id": (res or {}).get("id") or f"running:{job.path.name}/{trial_dir.name}",
        "paper": side.get("paper"),
        "benchmark": benchmark,
        "benchmark_version": benchmark_version,
        "task_id": str(task_name),
        "task_variant": side.get("task_variant") or "original",
        "agent": agent,
        "agent_version": agent_info.get("version"),
        "model": model,
        "provider": provider,
        "endpoint_id": side.get("endpoint_id"),
        "quantization": side.get("quantization"),
        "sampling": json.dumps(sampling, sort_keys=True),
        "effort": kwargs.get("reasoning_effort"),
        "seed": side.get("seed"),
        "sandbox": env_cfg.get("type") or env_cfg.get("import_path"),
        "harbor_version": job.harbor_version,
        "notes": side.get("notes"),
        "thread": job.thread,
        "job_name": job.config.get("job_name") or job.path.name,
        "trial_name": trial_dir.name,
        "dataset": dataset,
        "dataset_ref": dataset_ref,
        "task_digest": ((res or {}).get("task_id") or {}).get("ref") or task_cfg.get("ref"),
        "trial_dir": str(trial_dir),
        "trajectory_path": str(traj_path) if traj_path.is_file() else None,
    }
    for name in ("test-stdout.txt", "ctrf.json"):
        if (trial_dir / "verifier" / name).is_file():
            rec["verifier_log_path"] = str(trial_dir / "verifier" / name)
            break

    if registry is not None and rec["endpoint_id"] is None:
        ep = registry.match(provider=provider, model=model, base_url=agent_cfg.get("base_url") or kwargs.get("api_base"))
        if ep is not None:
            rec["endpoint_id"] = ep.id
            rec["quantization"] = rec["quantization"] or ep.quantization

    for key in ("n_turns", "n_tool_calls", "n_tool_parse_errors", "n_parse_warnings", "n_empty_replies"):
        rec[key] = traj.get(key)

    if res is None:  # still running (or killed before Harbor wrote a result)
        rec.update(
            outcome="running",
            input_tokens=traj.get("input_tokens"),
            output_tokens=traj.get("output_tokens"),
            cached_tokens=traj.get("cached_tokens"),
            cost_usd=traj.get("cost_usd"),
            cost_source="litellm" if traj.get("cost_usd") else "none",
        )
        return TrialRecord(**rec)

    ar = res.get("agent_result") or {}
    if not any(ar.get(k) is not None for k in ("n_input_tokens", "n_output_tokens", "cost_usd")) and res.get("step_results"):
        parts = [s.get("agent_result") or {} for s in res["step_results"]]
        ar = {
            k: (sum(p.get(k) or 0 for p in parts) if any(p.get(k) is not None for p in parts) else None)
            for k in ("n_input_tokens", "n_cache_tokens", "n_output_tokens", "cost_usd")
        }
        ar["metadata"] = None
    meta = ar.get("metadata") or {}
    latencies = meta.get("api_request_times_msec") or []

    exc = res.get("exception_info")
    if exc is None:
        for s in res.get("step_results") or []:
            if s.get("exception_info"):
                exc = s["exception_info"]
                break
    exc_type = (exc or {}).get("exception_type")
    cause = failure_cause(exc_type, (exc or {}).get("exception_message"))
    rewards = (res.get("verifier_result") or {}).get("rewards") or {}
    reward = rewards.get("reward")
    if reward is None and len(rewards) == 1:
        reward = next(iter(rewards.values()))

    infra = cause in INFRA_CAUSES
    if not infra and reward is None and cause not in AGENT_CAUSES and cause != "verifier_failed":
        infra = True  # finished without a reward and without an agent-side reason: nothing to score
        cause = cause or "unclassified"
    if infra:
        outcome = "infra"
    elif cause == "verifier_failed" or reward is None and cause not in AGENT_CAUSES:
        outcome = "verifier_error"
    else:
        outcome = "pass" if (reward or 0) >= 1.0 else "fail"
    scored = outcome in ("pass", "fail")

    cost = ar.get("cost_usd")
    cost_source = "litellm" if cost else "none"
    in_tok, out_tok, cache_tok = ar.get("n_input_tokens"), ar.get("n_output_tokens"), ar.get("n_cache_tokens")
    cost_registry = None
    if registry is not None and rec["endpoint_id"] and in_tok is not None:
        ep = registry.get(rec["endpoint_id"], None)
        if ep is not None:
            cost_registry = ep.cost_usd(input_tokens=in_tok, cached_tokens=cache_tok or 0, output_tokens=out_tok or 0)
            if not cost and cost_registry is not None:
                cost, cost_source = cost_registry, "registry"

    rec.update(
        started_at=_ts(res.get("started_at")),
        ended_at=_ts(res.get("finished_at")),
        wall_s=_span({"started_at": res.get("started_at"), "finished_at": res.get("finished_at")}),
        env_setup_s=_span(res.get("environment_setup")),
        agent_s=_span(res.get("agent_execution")),
        verifier_s=_span(res.get("verifier")),
        input_tokens=in_tok,
        output_tokens=out_tok,
        cached_tokens=cache_tok,
        cost_usd=cost,
        cost_source=cost_source,
        cost_usd_registry=cost_registry,
        n_turns=traj.get("n_turns") if traj.get("n_turns") is not None else meta.get("n_episodes"),
        n_summarizations=meta.get("summarization_count"),
        api_latency_ms_median=statistics.median(latencies) if latencies else None,
        http_errors=json.dumps(_http_errors(trial_dir, exc)),
        infra_failure=infra,
        reward=float(reward) if reward is not None else None,
        success=bool(scored and (reward or 0) >= 1.0),
        scored=scored,
        outcome=outcome,
        exception_type=exc_type,
        failure_cause=cause,
    )
    return TrialRecord(**rec)


def collect_job(job_dir: Path | str, root: Path | str | None = None, registry: Any | None = None,
                include_running: bool = True) -> list[TrialRecord]:
    job = load_job(Path(job_dir), Path(root) if root else None)
    records: list[TrialRecord] = []
    for child in sorted(job.path.iterdir()):
        if child.is_dir() and (child / "config.json").is_file():
            rec = collect_trial(child, job, registry)
            if rec is not None and (include_running or rec.outcome != "running"):
                records.append(rec)
    return records


def assign_attempts(df: pd.DataFrame) -> pd.DataFrame:
    """Fill ``attempt``: 1-based order of each trial among trials of its cell, by start time."""
    if df.empty:
        return df
    keys = list(CELL_KEYS)
    order = df.sort_values(["started_at", "trial_id"], na_position="last")
    df.loc[order.index, "attempt"] = order.groupby(keys, dropna=False, sort=False).cumcount().to_numpy() + 1
    df["attempt"] = df["attempt"].astype("Int64")
    return df


def to_frame(records: Iterable[TrialRecord]) -> pd.DataFrame:
    rows = [r.model_dump() for r in records]
    df = pd.DataFrame(rows, columns=list(COLUMNS))
    for col in ("started_at", "ended_at"):
        df[col] = pd.to_datetime(df[col], utc=True)
    for col in ("seed", "attempt", "input_tokens", "output_tokens", "cached_tokens", "n_turns", "n_tool_calls",
                "n_tool_parse_errors", "n_parse_warnings", "n_summarizations", "schema_version", "n_empty_replies"):
        df[col] = df[col].astype("Int64")
    return assign_attempts(df)


def collect(root: Path | str, registry: Any | None = None, include_running: bool = True) -> pd.DataFrame:
    """All trials of all Harbor jobs at or below ``root`` as a DataFrame in schema column order."""
    root = Path(root)
    records: list[TrialRecord] = []
    for job_dir in find_job_dirs(root):
        records.extend(collect_job(job_dir, root, registry, include_running))
    return to_frame(records)


def write_parquet(df: pd.DataFrame, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df[list(COLUMNS)], schema=arrow_schema(), preserve_index=False)
    pq.write_table(table, path)
    return path


def read_parquet(path: Path | str) -> pd.DataFrame:
    return pd.read_parquet(path)
