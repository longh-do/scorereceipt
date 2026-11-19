"""The trial record: one row per agent attempt.

This is the contract between the runner, the collector, the statistics and every paper's analysis.
Column names follow the harness specification; columns marked "extra" were added because real
Harbor output needed them. Add columns at the end; never rename or repurpose one.

Semantics worth knowing before using the table:

* ``input_tokens`` is the total prompt size summed over calls and INCLUDES cached tokens (Harbor's
  convention). ``cached_tokens`` is the part served from the provider's prompt cache.
* ``cost_usd`` is the best available figure for the trial; ``cost_source`` says where it came from
  (``litellm`` = the provider library's per-call cost, ``registry`` = tokens x registry prices,
  ``none`` = unknown).
* ``infra_failure`` marks trials whose outcome says nothing about the model: sandbox crashes, provider
  errors after retries, runner bugs, cancellations. They stay in the table, are excluded from success
  rates (``scored`` is False) and are reported separately. An agent that runs out of time or context is
  NOT an infra failure: it is a scored failure.
* ``success`` is ``reward >= 1.0`` for scored trials and False otherwise. Use ``scored`` as the denominator.
* ``seed`` is the replicate label the launcher gave (Claude 5.x and many hosts accept no sampling seed, so a
  "seed" is simply an independent repeat); ``attempt`` is the 1-based order of the trial among trials of the
  same cell (see ``CELL_KEYS``), by start time.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1

TaskVariant = str  # "original", "twin", "localized", ... free text; "original" is the default
Outcome = Literal["pass", "fail", "infra", "verifier_error", "running"]

# A cell is one (benchmark x task x agent x model endpoint x settings x sandbox) combination; repeats of a
# cell are seeds/attempts.
CELL_KEYS = (
    "benchmark",
    "benchmark_version",
    "task_id",
    "task_variant",
    "agent",
    "agent_version",
    "model",
    "provider",
    "endpoint_id",
    "effort",
    "sampling",
    "sandbox",
)


class TrialRecord(BaseModel):
    """One agent attempt on one task. See the module docstring for the semantics."""

    model_config = ConfigDict(extra="forbid")

    # identity
    trial_id: str = Field(description="Harbor trial UUID")
    paper: str | None = Field(default=None, description="study or paper label, from the job's scorereceipt.json sidecar")
    benchmark: str = Field(description="e.g. terminal-bench")
    benchmark_version: str | None = Field(default=None, description="e.g. 2.1")
    task_id: str = Field(description="task name as the benchmark publishes it, e.g. terminal-bench/fix-git")
    task_variant: TaskVariant = "original"
    # system under test
    agent: str = Field(description="agent scaffold, e.g. terminus-2")
    agent_version: str | None = None
    model: str | None = Field(default=None, description="model id as sent to the endpoint; None for oracle/nop")
    provider: str | None = Field(default=None, description="who serves the model, e.g. anthropic, fireworks")
    endpoint_id: str | None = Field(default=None, description="key into registry/endpoints.yaml")
    quantization: str | None = Field(default=None, description="as disclosed by the host; None if undisclosed")
    sampling: str = Field(default="{}", description="JSON object of sampling settings actually sent")
    effort: str | None = Field(default=None, description="reasoning effort sent, or None when nothing was sent")
    seed: int | None = Field(default=None, description="replicate label from the launcher")
    attempt: int | None = Field(default=None, description="1-based order among trials of the same cell")
    sandbox: str | None = Field(default=None, description="sandbox provider, e.g. daytona, e2b, docker")
    # timing
    started_at: datetime | None = None
    ended_at: datetime | None = None
    wall_s: float | None = Field(default=None, description="whole trial, sandbox start to verifier end")
    # usage
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    cost_usd: float | None = None
    n_turns: int | None = Field(default=None, description="model calls that produced an agent step")
    n_tool_calls: int | None = None
    n_tool_parse_errors: int | None = Field(default=None, description="agent replies the scaffold could not parse")
    http_errors: str = Field(default="[]", description="JSON list of provider/HTTP errors seen")
    # outcome
    infra_failure: bool = False
    reward: float | None = None
    success: bool = False
    verifier_log_path: str | None = None
    trajectory_path: str | None = None
    harbor_version: str | None = None
    notes: str | None = None
    # ---- extra columns (not in the first spec) ----
    schema_version: int = SCHEMA_VERSION
    thread: str | None = Field(default=None, description="team label from the results/<thread>/ folder, e.g. T01")
    job_name: str | None = None
    trial_name: str | None = None
    dataset: str | None = Field(default=None, description="registry dataset the task came from")
    dataset_ref: str | None = Field(default=None, description="dataset digest or version the job pinned")
    task_digest: str | None = Field(default=None, description="content digest of the task package")
    scored: bool = Field(default=False, description="counts toward success rates (finished, not an infra failure)")
    outcome: Outcome = "running"
    exception_type: str | None = None
    failure_cause: str | None = Field(default=None, description="Harbor's FailureCause for the first exception")
    env_setup_s: float | None = None
    agent_s: float | None = None
    verifier_s: float | None = None
    n_parse_warnings: int | None = Field(default=None, description="replies parsed with warnings")
    n_summarizations: int | None = Field(default=None, description="context summarisations by the scaffold")
    api_latency_ms_median: float | None = None
    cost_source: Literal["litellm", "registry", "none"] = "none"
    cost_usd_registry: float | None = Field(default=None, description="tokens x registry prices (no cache-write premium)")
    trial_dir: str | None = None
    n_empty_replies: int | None = Field(default=None, description="replies with no text and no tool call (refusals)")

    def cell(self) -> tuple[Any, ...]:
        return tuple(getattr(self, k) for k in CELL_KEYS)


def arrow_schema() -> pa.Schema:
    """Arrow schema for ``trials.parquet``; column order is the model's field order."""
    mapping = {
        "str": pa.string(),
        "int": pa.int64(),
        "float": pa.float64(),
        "bool": pa.bool_(),
        "datetime": pa.timestamp("us", tz="UTC"),
    }
    fields = []
    for name, info in TrialRecord.model_fields.items():
        ann = str(info.annotation)
        if "datetime" in ann:
            kind = "datetime"
        elif "bool" in ann:
            kind = "bool"
        elif "float" in ann:
            kind = "float"
        elif "int" in ann:
            kind = "int"
        else:
            kind = "str"
        fields.append(pa.field(name, mapping[kind]))
    return pa.schema(fields)


COLUMNS = tuple(TrialRecord.model_fields)
