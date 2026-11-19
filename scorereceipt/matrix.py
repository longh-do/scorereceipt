"""Experiments as data: a matrix file expands into cells, and each cell is one Harbor job.

A matrix is a YAML file (see ``matrices/example.yaml``)::

    name: h0-core            # becomes the job-name prefix
    paper: H0                # optional study label, copied into every trial row
    thread: T01              # optional team label: results go to results/<thread>/<name>/
    benchmark: terminal-bench@2.1          # key in registry/benchmarks.yaml
    tasks: all                             # or a list of task names
    exclude_tasks: []                      # removed from every endpoint
    exclude_tasks_by_endpoint:             # e.g. tasks a model's safeguards decline
      anthropic/claude-sonnet-5-5: [terminal-bench/vulnerable-secret]
    agents: [terminus-2]
    agent_import_paths: {terminus-2: "scorereceipt.agents.guarded:GuardedTerminus2"}
    endpoints: [anthropic/claude-sonnet-5-5, anthropic/claude-haiku-5-5]
    seeds: {anthropic/claude-sonnet-5-5: [1, 2], anthropic/claude-haiku-5-5: [1, 2, 3]}
    sandbox:
      default: daytona
      task_map: sandbox_plan.json   # {"tasks": {name: {"provider", "group"}}}: which provider runs which task
      concurrency: {e2b: 12, daytona: 2}
      group_concurrency: {daytona/C: 1}
      environment_kwargs: {e2b: {sandbox_timeout_secs: 3600}}
    cap_usd: 170

``expand`` yields one ``Cell`` per (seed, agent, endpoint, sandbox provider, group), seed-first, so seed 1 of
every endpoint runs before seed 2. ``Cell.job_config`` gives the Harbor JobConfig (with resolved headers: write
it with mode 0600 and never commit it); ``Cell.sidecar`` gives the ``scorereceipt.json`` the collector reads.
Relative paths in a matrix resolve against the matrix file's folder, then the workspace root.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from scorereceipt.endpoints import EndpointRegistry, registry_dir

BENCHMARKS_FILE = "benchmarks.yaml"
# Harbor's default no-retry list plus provider errors a retry cannot fix (a disabled organization answers 400).
NO_RETRY = sorted({
    "AgentTimeoutError", "VerifierTimeoutError", "RewardFileNotFoundError", "RewardFileEmptyError",
    "VerifierOutputParseError", "ApiUsageLimitError", "AgentSafetyRefusalError", "AgentAuthenticationError",
    "ModelNotFoundError", "UnsupportedModelParametersError",
    "BadRequestError", "AuthenticationError", "PermissionDeniedError", "NotFoundError", "BudgetExceededError",
    "AgentReplyLoopError",
})
DEFAULT_RETRY = {"max_retries": 3, "max_wait_sec": 120.0, "exclude_exceptions": NO_RETRY}


class TaskDefect(BaseModel):
    """A known problem with a task that says nothing about the agent (documented with evidence)."""

    kind: str  # verifier_broken | environment_dependent | solution_broken
    summary: str
    since: date | None = None
    evidence: str | None = None
    reported_by: str | None = None
    sandboxes: list[str] = Field(default_factory=list)  # where it applies; empty = everywhere
    excluded_from_score: bool = False  # every trial scores 0 whatever the agent does


class TaskInfo(BaseModel):
    name: str
    agent_timeout_sec: float | None = None
    verifier_timeout_sec: float | None = None
    cpus: int | None = None
    memory_mb: int | None = None
    storage_mb: int | None = None
    docker_image: str | None = None
    defects: list[TaskDefect] = Field(default_factory=list)


class Benchmark(BaseModel):
    id: str  # "terminal-bench@2.1"
    benchmark: str
    version: str | None = None
    dataset: str  # Harbor registry name
    ref: str | None = None  # digest to pin; None = not pinned
    n_tasks: int | None = None
    licence: str | None = None
    canary: str | None = None
    network: str | None = None
    notes: str | None = None
    tasks: list[TaskInfo] = Field(default_factory=list)

    def task_names(self) -> list[str]:
        return [t.name for t in self.tasks]


class BenchmarkRegistry(Mapping[str, Benchmark]):
    def __init__(self, items: Mapping[str, Benchmark]):
        self._items = dict(items)

    def __getitem__(self, key: str) -> Benchmark:
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)


def load_benchmarks(path: Path | str | None = None) -> BenchmarkRegistry:
    path = Path(path) if path else registry_dir() / BENCHMARKS_FILE
    data = yaml.safe_load(path.read_text()) or {}
    items = {key: Benchmark(id=key, **fields) for key, fields in (data.get("benchmarks") or {}).items()}
    return BenchmarkRegistry(items)


class SandboxPlan(BaseModel):
    default: str = "docker"
    concurrency: dict[str, int] = Field(default_factory=dict)
    task_map: dict[str, dict[str, Any]] | str | None = None
    group_concurrency: dict[str, int] = Field(default_factory=dict)  # "daytona/A" -> n
    environment_kwargs: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def resolve(self, base_dirs: list[Path]) -> dict[str, tuple[str, str | None]]:
        """Task name -> (provider, group). Tasks missing from the map use ``default`` and no group."""
        raw = self.task_map
        if isinstance(raw, str):
            path = _find(raw, base_dirs)
            raw = json.loads(path.read_text())
            raw = raw.get("tasks", raw)
        out: dict[str, tuple[str, str | None]] = {}
        for name, v in (raw or {}).items():
            out[name] = (v.get("provider") or self.default, v.get("group"))
        return out


def _find(rel: str, base_dirs: list[Path]) -> Path:
    p = Path(rel).expanduser()
    if p.is_absolute():
        return p
    for b in base_dirs:
        if (b / p).exists():
            return (b / p).resolve()
    raise FileNotFoundError(f"{rel} not found under {[str(b) for b in base_dirs]}")


class Matrix(BaseModel):
    name: str
    thread: str | None = None  # results/<thread>/<name>; None: results/<name>
    paper: str | None = None
    benchmark: str
    tasks: str | list[str] = "all"
    exclude_tasks: list[str] = Field(default_factory=list)
    exclude_tasks_by_endpoint: dict[str, list[str]] = Field(default_factory=dict)
    task_variant: str = "original"
    agents: list[str] = Field(default_factory=lambda: ["terminus-2"])
    agent_import_paths: dict[str, str] = Field(default_factory=dict)
    agent_kwargs: dict[str, dict[str, Any]] = Field(default_factory=dict)  # per agent, merged into kwargs
    endpoints: list[str]
    seeds: list[int] | dict[str, list[int]] = Field(default_factory=lambda: [1])
    sandbox: SandboxPlan = Field(default_factory=SandboxPlan)
    retry: dict[str, Any] = Field(default_factory=lambda: dict(DEFAULT_RETRY))
    cap_usd: float | None = None
    source: str | None = Field(default=None, description="file the matrix was loaded from")

    @field_validator("retry")
    @classmethod
    def _keep_safe_retry(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Settings given in a matrix are merged over the defaults, and errors a retry cannot fix (``NO_RETRY``)
        stay excluded: a matrix that only raises ``max_retries`` must not start retrying a refused account."""
        merged = {**DEFAULT_RETRY, **(value or {})}
        merged["exclude_exceptions"] = sorted(set(merged.get("exclude_exceptions") or []) | set(NO_RETRY))
        return merged

    def seeds_for(self, endpoint_id: str) -> list[int]:
        if isinstance(self.seeds, dict):
            return list(self.seeds.get(endpoint_id, []))
        return list(self.seeds)


def load_matrix(path: Path | str) -> Matrix:
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    return Matrix(**data, source=str(path.resolve()))


def _slug(text: str) -> str:
    return re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9.]+", "-", text.lower())).strip("-.")


class Cell(BaseModel):
    """One Harbor job: one agent x endpoint x seed x sandbox provider (x memory group), over a task list."""

    matrix: str
    thread: str | None = None
    paper: str | None
    benchmark: str  # benchmark id, e.g. terminal-bench@2.1
    benchmark_name: str
    benchmark_version: str | None
    dataset: str
    dataset_ref: str | None
    task_variant: str
    agent: str
    agent_import_path: str | None = None
    agent_kwargs: dict[str, Any] = Field(default_factory=dict)
    endpoint_id: str
    seed: int
    sandbox: str
    group: str | None = None
    tasks: list[str]
    n_concurrent: int
    retry: dict[str, Any] = Field(default_factory=lambda: dict(DEFAULT_RETRY))
    environment_kwargs: dict[str, Any] = Field(default_factory=dict)

    @property
    def job_name(self) -> str:
        parts = [self.matrix, self.endpoint_id.split("/", 1)[-1], self.agent, f"s{self.seed}", self.sandbox,
                 self.group or ""]
        return "-".join(_slug(p) for p in parts if p)

    def job_config(self, registry: EndpointRegistry, jobs_dir: Path | str,
                   env: Mapping[str, str] | None = None) -> dict[str, Any]:
        endpoint = registry[self.endpoint_id]
        agent = endpoint.harbor_agent(self.agent, env=env, extra_kwargs=self.agent_kwargs or None)
        if self.agent_import_path:
            agent.pop("name", None)
            agent = {"import_path": self.agent_import_path, **agent}
        environment: dict[str, Any] = {"type": self.sandbox}
        if self.environment_kwargs:
            environment["kwargs"] = dict(self.environment_kwargs)
        dataset: dict[str, Any] = {"name": self.dataset, "task_names": sorted(self.tasks)}
        if self.dataset_ref:
            dataset["ref"] = self.dataset_ref
        cfg: dict[str, Any] = {
            "job_name": self.job_name,
            "jobs_dir": str(jobs_dir),
            "n_attempts": 1,
            "n_concurrent_trials": self.n_concurrent,
            "retry": dict(self.retry),
            "environment": environment,
            "agents": [agent],
            "datasets": [dataset],
        }
        if self.sandbox == "daytona":
            # first use of an image on Daytona can take 10-25 minutes; an abandoned build keeps its quota share
            cfg["environment_build_timeout_multiplier"] = 6.0
        return cfg

    def sidecar(self, registry: EndpointRegistry | None = None) -> dict[str, Any]:
        ep = registry.get(self.endpoint_id) if registry is not None else None
        return {
            "paper": self.paper, "thread": self.thread, "matrix": self.matrix, "task_variant": self.task_variant,
            "endpoint_id": self.endpoint_id, "quantization": ep.quantization if ep is not None else None,
            "seed": self.seed, "benchmark": self.benchmark_name, "benchmark_version": self.benchmark_version,
        }


def expand(matrix: Matrix, benchmarks: Mapping[str, Benchmark], registry: EndpointRegistry,
           base_dirs: list[Path] | None = None) -> list[Cell]:
    """Cells of a matrix, seed-first. Raises KeyError for an unknown benchmark, endpoint or task."""
    bench = benchmarks[matrix.benchmark]
    known = bench.task_names()
    if matrix.tasks == "all":
        tasks = list(known)
    else:
        tasks = list(matrix.tasks)
        unknown = [t for t in tasks if known and t not in known]
        if unknown:
            raise KeyError(f"tasks not in {bench.id}: {unknown}")
    excluded = set(matrix.exclude_tasks)
    tasks = [t for t in tasks if t not in excluded]
    for ep in matrix.endpoints:
        if ep not in registry:
            raise KeyError(f"endpoint {ep} is not in the registry")
    if base_dirs is None:
        base_dirs = []
        if matrix.source:
            base_dirs.append(Path(matrix.source).parent)
        try:
            from scorereceipt.paths import workspace_root

            base_dirs.append(workspace_root())
        except Exception:  # noqa: BLE001, S110 - no workspace is fine when the map is inline or absolute
            pass
    task_map = matrix.sandbox.resolve(base_dirs)
    all_seeds = sorted({s for ep in matrix.endpoints for s in matrix.seeds_for(ep)})
    cells: list[Cell] = []
    for seed in all_seeds:
        for agent in matrix.agents:
            for ep in matrix.endpoints:
                if seed not in matrix.seeds_for(ep):
                    continue
                skip = set(matrix.exclude_tasks_by_endpoint.get(ep, []))
                groups: dict[tuple[str, str | None], list[str]] = {}
                for t in tasks:
                    if t in skip:
                        continue
                    groups.setdefault(task_map.get(t, (matrix.sandbox.default, None)), []).append(t)
                for (provider, group), names in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
                    n = matrix.sandbox.group_concurrency.get(f"{provider}/{group}") if group else None
                    n = n or matrix.sandbox.concurrency.get(provider, 4)
                    cells.append(Cell(
                        matrix=matrix.name, thread=matrix.thread, paper=matrix.paper, benchmark=bench.id,
                        benchmark_name=bench.benchmark, benchmark_version=bench.version, dataset=bench.dataset,
                        dataset_ref=bench.ref, task_variant=matrix.task_variant, agent=agent,
                        agent_import_path=matrix.agent_import_paths.get(agent),
                        agent_kwargs=matrix.agent_kwargs.get(agent, {}), endpoint_id=ep, seed=seed,
                        sandbox=provider, group=group, tasks=sorted(names), n_concurrent=max(1, min(n, len(names))),
                        retry=dict(matrix.retry), environment_kwargs=matrix.sandbox.environment_kwargs.get(provider, {}),
                    ))
    return cells
