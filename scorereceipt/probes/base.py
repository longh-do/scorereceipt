"""Shared plumbing for probes (conformance, contamination): one client per endpoint and one result row per item.

A probe module exposes::

    async def run(endpoint: Endpoint, out_dir: Path, *, cap_usd: float, **options) -> list[ProbeResult]

and sends its requests through ``EndpointClient``, which sends exactly what the registry entry says (model route,
base URL, headers, sampling, effort), meters cost, and stops at the cap::

    client = EndpointClient(endpoint, cap_usd=5.0, max_concurrency=8)
    reply = await client.chat([{"role": "user", "content": "..."}], max_tokens=256)
    reply.text, reply.tool_calls, reply.cost_usd, reply.stop_reason

``write_results`` writes a list of ``ProbeResult`` to parquet (one row per item; ``detail`` as JSON text).

The API key is read from ``endpoint.key_env`` at call time and never stored or printed. Errors from the provider are
returned in ``ChatResult.error`` (with ``http_status``) rather than raised, so one failed item does not end a probe,
except ``BudgetExceeded``, which is raised before a call once the cap is reached.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
from pydantic import BaseModel, Field

from scorereceipt.budget import BudgetExceeded

if TYPE_CHECKING:  # pragma: no cover
    from scorereceipt.endpoints import Endpoint


class ProbeResult(BaseModel):
    probe: str
    endpoint_id: str
    item_id: str
    ok: bool | None = None
    score: float | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: float | None = None
    http_status: int | None = None
    error: str | None = None
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ChatResult(BaseModel):
    text: str = ""
    reasoning: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    stop_reason: str | None = None
    model: str | None = None
    input_tokens: int | None = None
    cached_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: float | None = None
    http_status: int | None = None
    error: str | None = None
    logprobs: list[float] | None = None


class EndpointClient:
    """Async chat client for one registry endpoint, with a concurrency limit and a spend cap."""

    def __init__(self, endpoint: Endpoint, *, env: Mapping[str, str] | None = None, max_concurrency: int | None = None,
                 cap_usd: float | None = None, timeout_s: float = 600):
        self.endpoint = endpoint
        self._env = env
        self._sem = asyncio.Semaphore(max_concurrency or endpoint.max_concurrency or 8)
        self.cap_usd = cap_usd
        self.spent_usd = 0.0
        self.timeout_s = timeout_s

    def _request(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, max_tokens: int | None,
                 overrides: dict[str, Any]) -> dict[str, Any]:
        env = os.environ if self._env is None else self._env
        ep = self.endpoint
        req: dict[str, Any] = {"model": ep.litellm_model, "messages": messages, "drop_params": True,
                               "api_key": env.get(ep.key_env), "timeout": self.timeout_s}
        if ep.base_url:
            req["api_base"] = ep.base_url
        headers = ep.resolved_headers(env)
        if headers:
            req["extra_headers"] = headers
        if ep.sampling:
            req.update(ep.sampling)
        if ep.extra_body:
            req["extra_body"] = {**ep.extra_body, **(overrides.pop("extra_body", None) or {})}
        effort = overrides.pop("effort", "default")
        effort = ep.effort if effort == "default" else effort
        if effort:
            req["reasoning_effort"] = effort
        if tools:
            req["tools"] = tools
        if max_tokens is not None:
            req["max_tokens"] = max_tokens
        req.update(overrides)
        return req

    async def chat(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
                   max_tokens: int | None = None, **overrides: Any) -> ChatResult:
        if self.cap_usd is not None and self.spent_usd >= self.cap_usd:
            raise BudgetExceeded(f"probe spend ${self.spent_usd:.2f} reached the cap ${self.cap_usd:.2f}")
        import litellm

        req = self._request(messages, tools, max_tokens, dict(overrides))
        async with self._sem:
            t0 = time.perf_counter()
            try:
                resp = await litellm.acompletion(**req)
            except Exception as e:  # noqa: BLE001 - a provider error is a result, not a crash
                return ChatResult(error=f"{type(e).__name__}: {str(e)[:400]}",
                                  http_status=getattr(e, "status_code", None),
                                  latency_ms=(time.perf_counter() - t0) * 1000)
            latency = (time.perf_counter() - t0) * 1000
        return self._parse(resp, latency)

    def _parse(self, resp: Any, latency: float) -> ChatResult:
        choice = resp["choices"][0]
        msg = choice["message"]
        usage = getattr(resp, "usage", None)
        prompt = getattr(usage, "prompt_tokens", None)
        completion = getattr(usage, "completion_tokens", None)
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", None) if details is not None else None
        cost = None
        try:
            import litellm

            cost = float(litellm.completion_cost(completion_response=resp))
        except Exception:  # noqa: BLE001 - unknown model in LiteLLM's table
            cost = None
        if not cost and prompt is not None:
            cost = self.endpoint.cost_usd(input_tokens=prompt, output_tokens=completion or 0, cached_tokens=cached or 0)
        self.spent_usd += cost or 0.0
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
            name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", None)
            args = fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", None)
            calls.append({"name": name, "arguments": args})
        lp = None
        logprobs = choice.get("logprobs") if hasattr(choice, "get") else None
        if logprobs and isinstance(logprobs, dict) and logprobs.get("content"):
            lp = [x.get("logprob") for x in logprobs["content"] if isinstance(x, dict)]
        return ChatResult(text=msg.get("content") or "", reasoning=msg.get("reasoning_content"), tool_calls=calls,
                          stop_reason=choice.get("finish_reason"), model=resp.get("model"), input_tokens=prompt,
                          cached_tokens=cached, output_tokens=completion, cost_usd=cost, latency_ms=latency,
                          http_status=200, logprobs=lp)


def write_results(results: Iterable[ProbeResult], path: Path | str) -> Path:
    """One parquet row per item; ``detail`` is stored as JSON text."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        d = r.model_dump()
        d["detail"] = json.dumps(d["detail"], sort_keys=True, default=str)
        rows.append(d)
    pd.DataFrame(rows, columns=list(ProbeResult.model_fields)).to_parquet(path, index=False)
    return path
