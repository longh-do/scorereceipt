"""The endpoint registry: which model, served by whom, at what price, and how Harbor reaches it.

``registry/endpoints.yaml`` holds one entry per (model, provider) pair under a top-level ``endpoints``
mapping; the key is the endpoint id, ``"<provider>/<model>"``. This module loads the file and answers what
the rest of the pipeline asks about an endpoint::

    from scorereceipt.endpoints import check_environment, load_endpoints

    registry = load_endpoints()                   # read-only mapping: endpoint id -> Endpoint
    ep = registry["anthropic/claude-haiku-5-5"]
    ep.key_present()                              # is the API key variable set? (the key is never read out)
    ep.cost_usd(input_tokens=120_000, cached_tokens=100_000, output_tokens=3_000)    # USD; None if unpriced
    ep.harbor_agent()                             # the entry for ``agents`` in a Harbor job config
    registry.match(provider="anthropic", model="claude-haiku-5-5")    # the endpoint a recorded trial used
    registry.for_model("claude-haiku-5-5")        # every host of one model
    check_environment()                           # [] when nothing in the environment would misroute calls

Conventions

* Prices are USD per million tokens. A price tier replaces the whole rate card for a call whose prompt is
  longer than the tier's ``above_prompt_tokens``.
* Token counts follow Harbor: ``input_tokens`` INCLUDES the tokens read from the prompt cache and the tokens
  written to it.
* Secrets never enter the registry and are never printed, logged or put into an error message. A key is
  named by its environment variable (``key_env``); header values may be ``${VAR}`` templates that are filled
  in from the environment only when a job is launched (``resolved_headers``, ``harbor_agent``). A filled-in
  agent config therefore holds real values: write it only where Harbor needs it and scrub it before release.
* ``sampling`` and ``effort`` are what the runner sends; empty or ``None`` means nothing is sent, so the API
  default applies.

Where the file is: ``registry/endpoints.yaml`` in the repository this package was installed from, or in the
folder named by the ``SCORERECEIPT_REGISTRY`` environment variable (``registry_dir``).
"""
from __future__ import annotations

import copy
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

REGISTRY_ENV = "SCORERECEIPT_REGISTRY"  # folder that holds endpoints.yaml; overrides the repository's registry/
LEGACY_REGISTRY_ENV = "AGENTAUDIT_REGISTRY"  # the old name, still read
ENDPOINTS_FILE = "endpoints.yaml"

# Claude Code sets these for its own use, and LiteLLM would follow them: Anthropic calls would go to another
# URL or carry another credential than the registry says.
MISROUTING_VARIABLES = ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_BASE", "ANTHROPIC_AUTH_TOKEN")

ApiFormat = Literal[
    "anthropic_messages", "openai_chat_completions", "openai_responses", "google_generate_content", "litellm"
]

_TEMPLATE_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class MissingEnvError(KeyError):
    """An environment variable that an endpoint needs is unset or empty.

    ``variable`` is the variable's name. The message names the variable and never contains a value.
    """

    def __init__(self, variable: str, needed_for: str | None = None) -> None:
        super().__init__(variable)
        self.variable = variable
        self.needed_for = needed_for

    def __str__(self) -> str:  # KeyError alone would print only the quoted name
        reason = f" (needed for {self.needed_for})" if self.needed_for else ""
        return f"environment variable {self.variable} is not set or is empty{reason}"


def _environment(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def _fill(template: str, env: Mapping[str, str], needed_for: str) -> str:
    """``template`` with every ``${VAR}`` replaced by the variable's value."""

    def value(found: re.Match[str]) -> str:
        name = found.group(1)
        if not env.get(name):
            raise MissingEnvError(name, needed_for)
        return env[name]

    return _TEMPLATE_RE.sub(value, template)


def _merge_kwargs(base: dict[str, Any], extra: Mapping[str, Any] | None) -> dict[str, Any]:
    """``base`` updated with ``extra``; ``llm_kwargs`` is merged key by key instead of being replaced."""
    extra = extra or {}
    merged = {**base, **extra}
    if "llm_kwargs" in base and "llm_kwargs" in extra:
        merged["llm_kwargs"] = {**base["llm_kwargs"], **extra["llm_kwargs"]}
    return merged


class PriceTier(BaseModel):
    """The rate card for calls whose prompt is longer than ``above_prompt_tokens``."""

    model_config = ConfigDict(extra="forbid")

    above_prompt_tokens: int
    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None


class Prices(BaseModel):
    """USD per million tokens. Without a cache price, cached tokens are billed at the input price."""

    model_config = ConfigDict(extra="forbid")

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None
    tiers: list[PriceTier] = Field(default_factory=list)


def _rate_card(prices: Prices, prompt_tokens_per_call: int | None) -> Prices | PriceTier:
    """The base card, or the highest tier whose threshold the call's prompt exceeds."""
    if prompt_tokens_per_call is None:
        return prices
    reached = [tier for tier in prices.tiers if prompt_tokens_per_call > tier.above_prompt_tokens]
    return max(reached, key=lambda tier: tier.above_prompt_tokens, default=prices)


class Endpoint(BaseModel):
    """One (model, provider) pair: how to reach it, what it costs and what is known about it."""

    model_config = ConfigDict(extra="forbid")

    id: str  # "<provider>/<model>", the key in endpoints.yaml
    model: str  # id sent to the API
    provider: str  # who serves the model
    maker: str | None = None  # who made the weights
    litellm_model: str  # what Harbor gets as model_name, e.g. "anthropic/claude-haiku-5-5"
    api_format: ApiFormat
    base_url: str | None = None
    key_env: str  # name of the environment variable that holds the API key
    extra_headers: dict[str, str] = Field(default_factory=dict)  # values may be "${VAR}" templates
    prices: Prices | None = None
    quantization: str | None = None  # as the host discloses it; None = undisclosed
    context_tokens: int | None = None
    max_output_tokens: int | None = None
    sampling: dict[str, Any] = Field(default_factory=dict)  # parameters to send; empty = send nothing
    extra_body: dict[str, Any] = Field(default_factory=dict)  # merged into every request body (e.g. OpenRouter pins)
    max_tokens: int | None = None  # output budget sent per call on OpenAI-compatible routes; None = max_output_tokens
    effort: str | None = None  # reasoning effort to send; None = send nothing
    reference: bool = False  # the model maker's own API
    released: date | None = None  # model release date
    max_concurrency: int | None = None
    verified: date | None = None  # last successful test call; None = never tested
    notes: str | None = None

    def key_present(self, env: Mapping[str, str] | None = None) -> bool:
        """True when the key variable (``key_env``) is set and not empty in ``env`` (default: os.environ)."""
        return bool(_environment(env).get(self.key_env))

    def resolved_headers(self, env: Mapping[str, str] | None = None) -> dict[str, str]:
        """``extra_headers`` with every ``${VAR}`` filled in from ``env`` (default: os.environ).

        Raises ``MissingEnvError`` naming the variable when one is unset or empty. The result holds real
        values: pass it to Harbor, never print it.
        """
        environment = _environment(env)
        return {
            name: _fill(template, environment, f"header {name!r} of endpoint {self.id}")
            for name, template in self.extra_headers.items()
        }

    def cost_usd(self, *, input_tokens: int, output_tokens: int, cached_tokens: int = 0,
                 cache_write_tokens: int = 0, prompt_tokens_per_call: int | None = None) -> float | None:
        """Cost in USD at the registry's prices, or ``None`` when the endpoint has no prices.

        ``input_tokens`` INCLUDES ``cached_tokens`` (read from the prompt cache) and ``cache_write_tokens``
        (written to it), as Harbor counts them; the rest is billed at the input price. A missing cache-read
        or cache-write price falls back to the input price.

        ``prompt_tokens_per_call`` chooses the rate card: when it exceeds a tier's ``above_prompt_tokens``
        that tier prices the whole call (the highest such tier wins). ``None`` means the base card; use it
        for totals over many calls whose sizes are unknown.
        """
        if self.prices is None:
            return None
        card = _rate_card(self.prices, prompt_tokens_per_call)
        cache_read = card.input if card.cache_read is None else card.cache_read
        cache_write = card.input if card.cache_write is None else card.cache_write
        uncached_tokens = input_tokens - cached_tokens - cache_write_tokens
        total = (uncached_tokens * card.input + cached_tokens * cache_read + cache_write_tokens * cache_write
                 + output_tokens * card.output)
        return total / 1_000_000

    def output_budget(self) -> int:
        """``max_tokens`` sent per call on OpenAI-compatible routes (hosts' own defaults can be very small)."""
        return self.max_tokens or self.max_output_tokens or 32_768

    def litellm_model_info(self) -> dict[str, Any]:
        """LiteLLM ``model_info`` for a route LiteLLM cannot look up (``openai/<model>`` on a custom base URL).

        Carries the registry's prices, so Harbor's own cost field (LiteLLM's price) and every spend cap work, and the
        context limit minus the output budget, so terminus-2 summarises before the host rejects an over-long prompt.
        """
        out = self.output_budget()
        info: dict[str, Any] = {"litellm_provider": "openai", "mode": "chat", "max_output_tokens": out}
        if self.context_tokens:
            info["max_input_tokens"] = max(self.context_tokens - out, 1024)
            info["max_tokens"] = self.context_tokens
        if self.prices is not None:
            info["input_cost_per_token"] = self.prices.input / 1e6
            info["output_cost_per_token"] = self.prices.output / 1e6
            if self.prices.cache_read is not None:
                info["cache_read_input_token_cost"] = self.prices.cache_read / 1e6
        return info

    def harbor_agent(self, agent: str = "terminus-2", *, effort: str | None | Literal["default"] = "default",
                     env: Mapping[str, str] | None = None,
                     extra_kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
        """A Harbor ``AgentConfig`` (one entry of ``agents`` in a job config) for ``agent`` on this endpoint.

        For ``anthropic_messages`` the route goes into the agent's kwargs, as LiteLLM's Anthropic client
        wants it (LiteLLM reads the key from the environment)::

            {"name": agent, "model_name": litellm_model,
             "kwargs": {"api_base": base_url, "llm_kwargs": {"extra_headers": {...}},
                        "reasoning_effort": effort}}

        For ``litellm`` (LiteLLM's own provider route, such as ``fireworks_ai/...``) only the model name is set;
        LiteLLM finds the host, the key variable and the prices itself.

        For every other format Harbor's own connection fields carry the route::

            {"name": agent, "model_name": litellm_model, "base_url": base_url,
             "model_api_key_name": key_env, "model_api_format": api_format,
             "kwargs": {"llm_kwargs": {"extra_headers": {...}}, "reasoning_effort": effort}}

        A key appears only when there is something to send: no ``api_base`` or ``base_url`` without a base
        URL, no ``llm_kwargs`` without headers, no ``reasoning_effort`` without an effort. OpenAI-compatible routes
        also get ``model_info`` (registry prices and limits, see ``litellm_model_info``) and
        ``llm_call_kwargs={"max_tokens": ...}``; a non-empty ``extra_body`` goes into ``llm_call_kwargs`` too.

        ``effort``: ``"default"`` sends the endpoint's own ``effort``, ``None`` sends nothing, any other
        string is sent instead. ``sampling`` entries are added to the kwargs. ``extra_kwargs`` are applied
        last and replace same-named kwargs, except ``llm_kwargs``, which is merged key by key (so an
        ``extra_headers`` given there replaces the endpoint's headers as a whole).

        Header templates are filled in from ``env`` (default: os.environ), so the result holds real values;
        ``MissingEnvError`` is raised when a variable is unset or empty.
        """
        config: dict[str, Any] = {"name": agent, "model_name": self.litellm_model}
        kwargs: dict[str, Any] = {}
        if self.api_format == "anthropic_messages":
            if self.base_url is not None:
                kwargs["api_base"] = self.base_url
        elif self.api_format == "litellm":
            # LiteLLM's own provider route (e.g. "fireworks_ai/..."): LiteLLM knows the host, its key variable and
            # its prices, so Harbor's cost field is right without a custom price table
            if self.base_url is not None:
                kwargs["api_base"] = self.base_url
        else:
            if self.base_url is not None:
                config["base_url"] = self.base_url
            config["model_api_key_name"] = self.key_env
            config["model_api_format"] = self.api_format
        headers = self.resolved_headers(env)
        if headers:
            kwargs["llm_kwargs"] = {"extra_headers": headers}
        sent_effort = self.effort if effort == "default" else effort
        if sent_effort is not None:
            kwargs["reasoning_effort"] = sent_effort
        call_kwargs: dict[str, Any] = {}
        if self.api_format in ("openai_chat_completions", "openai_responses"):
            # LiteLLM cannot price or size "openai/<model>" on a custom host: hand it the registry's numbers, and send
            # an explicit output budget (some hosts default to a few thousand tokens)
            kwargs["model_info"] = self.litellm_model_info()
            call_kwargs["max_tokens"] = self.output_budget()
        if self.extra_body:
            call_kwargs["extra_body"] = copy.deepcopy(self.extra_body)
        if call_kwargs:
            kwargs["llm_call_kwargs"] = call_kwargs
        config["kwargs"] = copy.deepcopy(_merge_kwargs(_merge_kwargs(kwargs, self.sampling), extra_kwargs))
        return config


def _named(endpoint: Endpoint, provider: str | None, model: str) -> bool:
    """Is ``provider`` + ``model`` this endpoint, in the registry's names or in the names Harbor records?"""
    if provider is None:
        return model in (endpoint.model, endpoint.litellm_model)
    return ((provider, model) == (endpoint.provider, endpoint.model)
            or f"{provider}/{model}" == endpoint.litellm_model)


def _same_url(a: str, b: str | None) -> bool:
    return b is not None and a.rstrip("/") == b.rstrip("/")


class EndpointRegistry(Mapping[str, Endpoint]):
    """Read-only mapping from endpoint id to ``Endpoint``, in the order of the registry file."""

    def __init__(self, endpoints: Iterable[Endpoint] | Mapping[str, Endpoint] = ()) -> None:
        values = endpoints.values() if isinstance(endpoints, Mapping) else endpoints
        self._by_id: dict[str, Endpoint] = {endpoint.id: endpoint for endpoint in values}

    def __getitem__(self, endpoint_id: str) -> Endpoint:
        return self._by_id[endpoint_id]

    def __iter__(self) -> Iterator[str]:
        return iter(self._by_id)

    def __len__(self) -> int:
        return len(self._by_id)

    def match(self, *, provider: str | None, model: str | None,
              base_url: str | None = None) -> Endpoint | None:
        """The endpoint that a recorded run used, or ``None`` when no endpoint or more than one fits.

        ``provider`` and ``model`` may be the registry's (``provider`` and ``model`` of an entry) or the
        pair Harbor records in a trial's ``agent_info.model_info``, which is LiteLLM's split of
        ``litellm_model`` (``"openai"`` + the host's model id for an OpenAI-compatible host). With
        ``provider=None`` the model alone decides. When ``base_url`` is given the endpoint's base URL must
        equal it (a trailing slash is ignored), which is what tells OpenAI-compatible hosts apart.
        """
        if not model:
            return None
        found = [
            endpoint for endpoint in self._by_id.values()
            if _named(endpoint, provider, model) and (not base_url or _same_url(base_url, endpoint.base_url))
        ]
        return found[0] if len(found) == 1 else None

    def for_model(self, model: str) -> list[Endpoint]:
        """Every endpoint that serves ``model``, in registry order.

        ``model`` is either the id sent to the API (``Endpoint.model``) or the model part of an endpoint id
        (``"<provider>/<model>"``), the name that hosts of the same weights share.
        """
        return [
            endpoint for endpoint in self._by_id.values()
            if model in (endpoint.model, endpoint.id.partition("/")[2])
        ]


def registry_dir() -> Path:
    """The folder that holds the registry files.

    ``$SCORERECEIPT_REGISTRY`` when set; else the repository's ``registry/`` (a source checkout or editable
    install); else the copy packaged inside ``scorereceipt/registry/`` (an installed wheel).
    """
    override = os.environ.get(REGISTRY_ENV) or os.environ.get(LEGACY_REGISTRY_ENV)
    if override:
        return Path(override).expanduser()
    here = Path(__file__).resolve().parent
    repository = here.parent / "registry"
    return repository if (repository / ENDPOINTS_FILE).exists() else here / "registry"


def _entry(path: Path, endpoint_id: str, fields: Any) -> Endpoint:
    """One registry entry as an ``Endpoint`` whose id is the entry's key."""
    try:
        return Endpoint.model_validate({**fields, "id": endpoint_id})
    except (TypeError, ValidationError) as error:
        raise ValueError(f"{path}: endpoint {endpoint_id!r} is not valid: {error}") from error


def load_endpoints(path: Path | None = None) -> EndpointRegistry:
    """Load an endpoint registry file (default: ``endpoints.yaml`` in ``registry_dir()``).

    Raises ``ValueError`` naming the file and the entry when an entry is not a valid ``Endpoint`` (a missing
    field, a wrong type, or an unknown key such as a misspelt field name).
    """
    path = Path(path) if path is not None else registry_dir() / ENDPOINTS_FILE
    match yaml.safe_load(path.read_text(encoding="utf-8")):
        case {"endpoints": dict(entries)}:
            return EndpointRegistry(_entry(path, key, fields) for key, fields in entries.items())
        case _:
            raise ValueError(f"{path}: expected a top-level 'endpoints' mapping of endpoint id to entry")


def check_environment(env: Mapping[str, str] | None = None) -> list[str]:
    """Problems in ``env`` (default: os.environ) that must be fixed before any run; empty when there are none.

    One line per variable in ``MISROUTING_VARIABLES`` that is set and not empty. The lines name variables and
    never show their values.
    """
    environment = _environment(env)
    return [
        f"{name} is set: LiteLLM would follow it instead of the registry's route. Unset it before running."
        for name in MISROUTING_VARIABLES
        if environment.get(name)
    ]
