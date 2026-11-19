"""Tests for scorereceipt.endpoints (no network; every environment value here is fake)."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path

import pytest

import scorereceipt
from scorereceipt.endpoints import (
    MISROUTING_VARIABLES,
    REGISTRY_ENV,
    Endpoint,
    EndpointRegistry,
    MissingEnvError,
    check_environment,
    load_endpoints,
    registry_dir,
)

ENV = {"ANTHROPIC_API_KEY": "fake-key-value", "ANTHROPIC_WORKSPACE_ID": "fake-workspace-value"}


def anthropic_endpoint(**overrides) -> Endpoint:
    """An endpoint of the Anthropic API family (prices: input 2.0, output 10.0, cache 0.1 / 2.5)."""
    fields = {
        "id": "anthropic/claude-test",
        "model": "claude-test",
        "provider": "anthropic",
        "litellm_model": "anthropic/claude-test",
        "api_format": "anthropic_messages",
        "base_url": "https://api.anthropic.com",
        "key_env": "ANTHROPIC_API_KEY",
        "extra_headers": {"anthropic-workspace-id": "${ANTHROPIC_WORKSPACE_ID}"},
        "prices": {"input": 2.0, "output": 10.0, "cache_read": 0.1, "cache_write": 2.5},
        "effort": "high",
    }
    return Endpoint(**{**fields, **overrides})


def openai_endpoint(**overrides) -> Endpoint:
    """An OpenAI-compatible host of an open model (prices: input 0.6, output 2.4, no cache prices)."""
    fields = {
        "id": "hosta/open-model",
        "model": "accounts/hosta/models/open-model",
        "provider": "hosta",
        "litellm_model": "openai/accounts/hosta/models/open-model",
        "api_format": "openai_chat_completions",
        "base_url": "https://api.hosta.example/v1",
        "key_env": "HOSTA_API_KEY",
        "prices": {"input": 0.6, "output": 2.4},
    }
    return Endpoint(**{**fields, **overrides})


@pytest.fixture
def registry(monkeypatch) -> EndpointRegistry:
    """The repository's own registry/endpoints.yaml."""
    monkeypatch.delenv(REGISTRY_ENV, raising=False)
    return load_endpoints()


@pytest.fixture
def hosts() -> EndpointRegistry:
    """An Anthropic endpoint and three OpenAI-compatible hosts of one model; hostb and hostc share its id."""

    def host(name: str, base_url: str) -> Endpoint:
        return openai_endpoint(id=f"{name}/open-model", provider=name, base_url=base_url,
                               model="org/open-model", litellm_model="openai/org/open-model")

    return EndpointRegistry([
        anthropic_endpoint(),
        openai_endpoint(),
        host("hostb", "https://api.hostb.example/v1"),
        host("hostc", "https://api.hostc.example/v1/"),
    ])


# ---- prices ------------------------------------------------------------------------------------------------


def test_cost_is_tokens_times_usd_per_million():
    endpoint = anthropic_endpoint()
    assert endpoint.cost_usd(input_tokens=1_000_000, output_tokens=100_000) == pytest.approx(2.0 + 1.0)
    assert endpoint.cost_usd(input_tokens=0, output_tokens=0) == 0


def test_input_tokens_include_cache_reads_and_cache_writes():
    cost = anthropic_endpoint().cost_usd(
        input_tokens=1_000_000, cached_tokens=600_000, cache_write_tokens=100_000, output_tokens=50_000
    )
    # 300k uncached x 2.0 + 600k read x 0.1 + 100k written x 2.5 + 50k output x 10.0, per million
    assert cost == pytest.approx(0.6 + 0.06 + 0.25 + 0.5)


def test_a_missing_cache_price_falls_back_to_the_input_price():
    usage = {"input_tokens": 1_000_000, "cached_tokens": 700_000, "cache_write_tokens": 200_000}
    assert openai_endpoint().cost_usd(**usage, output_tokens=0) == pytest.approx(0.6)  # all at input price
    only_read = openai_endpoint(prices={"input": 0.6, "output": 2.4, "cache_read": 0.06})
    # 100k uncached x 0.6 + 700k read x 0.06 + 200k written x 0.6 (no write price), per million
    assert only_read.cost_usd(**usage, output_tokens=0) == pytest.approx(0.06 + 0.042 + 0.12)


def test_an_endpoint_without_prices_has_no_cost():
    assert openai_endpoint(prices=None).cost_usd(input_tokens=1_000, output_tokens=1_000) is None


def test_haiku_5_5_charges_the_higher_rate_card_for_prompts_over_100k_tokens(fixture_registry):
    registry = fixture_registry
    haiku = registry["anthropic/claude-haiku-5-5"]
    usage = {"input_tokens": 200_000, "cached_tokens": 150_000, "cache_write_tokens": 20_000,
             "output_tokens": 10_000}
    base = (30_000 * 0.1 + 150_000 * 0.01 + 20_000 * 0.125 + 10_000 * 0.5) / 1e6
    tier = (30_000 * 0.5 + 150_000 * 0.05 + 20_000 * 0.625 + 10_000 * 2.5) / 1e6
    assert haiku.cost_usd(**usage) == pytest.approx(base)  # call size unknown: the base card
    assert haiku.cost_usd(**usage, prompt_tokens_per_call=100_000) == pytest.approx(base)  # not over 100k
    assert haiku.cost_usd(**usage, prompt_tokens_per_call=100_001) == pytest.approx(tier)  # the whole call


def test_the_highest_tier_that_the_prompt_exceeds_prices_the_call():
    tiers = [
        {"above_prompt_tokens": 200_000, "input": 4.0, "output": 4.0},
        {"above_prompt_tokens": 100_000, "input": 2.0, "output": 2.0},
    ]
    endpoint = openai_endpoint(prices={"input": 1.0, "output": 1.0, "tiers": tiers})
    costs = [
        endpoint.cost_usd(input_tokens=1_000_000, output_tokens=0, prompt_tokens_per_call=prompt)
        for prompt in (50_000, 150_000, 200_000, 250_000)
    ]
    assert costs == pytest.approx([1.0, 2.0, 2.0, 4.0])


def test_a_tier_without_cache_prices_bills_cached_tokens_at_its_own_input_price():
    tier = {"above_prompt_tokens": 100_000, "input": 3.0, "output": 3.0}
    endpoint = openai_endpoint(prices={"input": 1.0, "output": 1.0, "cache_read": 0.1, "tiers": [tier]})
    usage = {"input_tokens": 1_000_000, "cached_tokens": 1_000_000, "output_tokens": 0}
    assert endpoint.cost_usd(**usage, prompt_tokens_per_call=150_000) == pytest.approx(3.0)
    assert endpoint.cost_usd(**usage) == pytest.approx(0.1)


# ---- keys and headers --------------------------------------------------------------------------------------


def test_key_present_says_whether_the_key_variable_is_set_and_not_empty(monkeypatch):
    endpoint = anthropic_endpoint()
    assert endpoint.key_present({"ANTHROPIC_API_KEY": "fake-key-value"}) is True
    assert endpoint.key_present({"ANTHROPIC_API_KEY": ""}) is False
    assert endpoint.key_present({"SOME_OTHER_KEY": "fake-key-value"}) is False
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-value")  # no mapping given: the process environment
    assert endpoint.key_present() is True
    assert endpoint.key_present({}) is False  # a mapping that is given is the only one read, even if empty
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert endpoint.key_present() is False


def test_resolved_headers_fill_templates_from_the_given_environment():
    templates = {
        "anthropic-workspace-id": "${ANTHROPIC_WORKSPACE_ID}",
        "authorization": "Bearer ${ANTHROPIC_API_KEY}",
        "x-plain": "as-is",
    }
    endpoint = anthropic_endpoint(extra_headers=templates)
    assert endpoint.resolved_headers(ENV) == {
        "anthropic-workspace-id": "fake-workspace-value",
        "authorization": "Bearer fake-key-value",
        "x-plain": "as-is",
    }
    assert endpoint.extra_headers == templates  # the entry itself keeps the templates


def test_resolved_headers_default_to_the_process_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "fake-workspace-value")
    assert anthropic_endpoint().resolved_headers() == {"anthropic-workspace-id": "fake-workspace-value"}
    with pytest.raises(MissingEnvError):  # a mapping that is given is the only one read, even if empty
        anthropic_endpoint().resolved_headers({})


@pytest.mark.parametrize("workspace", [{}, {"ANTHROPIC_WORKSPACE_ID": ""}], ids=["unset", "empty"])
@pytest.mark.parametrize("as_mapping", [True, False], ids=["mapping", "process-environment"])
def test_a_missing_variable_error_names_the_variable_and_shows_no_value(monkeypatch, workspace, as_mapping):
    secrets = {"ANTHROPIC_API_KEY": "fake-key-value", "OTHER_ID": "fake-other-value"}
    env = {**secrets, **workspace}
    monkeypatch.delenv("ANTHROPIC_WORKSPACE_ID", raising=False)
    if not as_mapping:
        for name, value in env.items():
            monkeypatch.setenv(name, value)
    endpoint = anthropic_endpoint(
        extra_headers={"x-other": "${OTHER_ID}", "anthropic-workspace-id": "${ANTHROPIC_WORKSPACE_ID}"}
    )
    with pytest.raises(MissingEnvError) as caught:
        endpoint.resolved_headers(env if as_mapping else None)
    error = caught.value
    assert isinstance(error, KeyError)
    assert error.variable == "ANTHROPIC_WORKSPACE_ID" and "ANTHROPIC_WORKSPACE_ID" in str(error)
    shown = f"{error} {error!r} {error.args}"
    assert not any(value in shown for value in secrets.values())


# ---- Harbor agent config -----------------------------------------------------------------------------------


def test_harbor_agent_for_an_anthropic_endpoint_is_the_config_the_pilot_ran(fixture_registry):
    registry = fixture_registry
    assert registry["anthropic/claude-sonnet-5-5"].harbor_agent(env=ENV) == {
        "name": "terminus-2",
        "model_name": "anthropic/claude-sonnet-5-5",
        "kwargs": {
            "api_base": "https://api.anthropic.com",
            "llm_kwargs": {"extra_headers": {"anthropic-workspace-id": "fake-workspace-value"}},
            "reasoning_effort": "high",
        },
    }


def route_free(kwargs: dict) -> dict:
    """kwargs without the fields every OpenAI-compatible route adds (prices, limits, output budget)."""
    return {k: v for k, v in kwargs.items() if k not in ("model_info", "llm_call_kwargs")}


def test_harbor_agent_for_an_openai_compatible_endpoint_uses_harbors_connection_fields():
    agent = openai_endpoint().harbor_agent(env={})
    assert agent["kwargs"]["llm_call_kwargs"] == {"max_tokens": 32_768}
    assert agent["kwargs"]["model_info"]["litellm_provider"] == "openai"
    assert {**agent, "kwargs": route_free(agent["kwargs"])} == {
        "name": "terminus-2",
        "model_name": "openai/accounts/hosta/models/open-model",
        "base_url": "https://api.hosta.example/v1",
        "model_api_key_name": "HOSTA_API_KEY",
        "model_api_format": "openai_chat_completions",
        "kwargs": {},
    }


def test_an_openai_compatible_endpoint_sends_headers_and_effort_only_when_it_has_them():
    endpoint = openai_endpoint(
        extra_headers={"x-team": "${TEAM}"}, effort="medium", api_format="openai_responses"
    )
    agent = endpoint.harbor_agent("another-agent", env={"TEAM": "fake-team-value"})
    assert (agent["name"], agent["model_api_format"]) == ("another-agent", "openai_responses")
    assert route_free(agent["kwargs"]) == {
        "llm_kwargs": {"extra_headers": {"x-team": "fake-team-value"}},
        "reasoning_effort": "medium",
    }


def test_effort_default_sends_the_endpoints_own_none_sends_nothing_and_a_string_overrides():
    with_effort, without_effort = anthropic_endpoint(effort="high"), anthropic_endpoint(effort=None)
    assert with_effort.harbor_agent(env=ENV)["kwargs"]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in without_effort.harbor_agent(env=ENV)["kwargs"]
    assert "reasoning_effort" not in with_effort.harbor_agent(effort=None, env=ENV)["kwargs"]
    assert with_effort.harbor_agent(effort="low", env=ENV)["kwargs"]["reasoning_effort"] == "low"
    assert without_effort.harbor_agent(effort="max", env=ENV)["kwargs"]["reasoning_effort"] == "max"


def test_sampling_entries_are_added_to_the_kwargs():
    agent = openai_endpoint(sampling={"temperature": 0.2, "top_p": 0.9}).harbor_agent(env={})
    assert route_free(agent["kwargs"]) == {"temperature": 0.2, "top_p": 0.9}


def test_extra_kwargs_come_last_and_llm_kwargs_are_merged_one_level_deep():
    endpoint = anthropic_endpoint(sampling={"temperature": 0.2})
    extra = {"max_turns": 50, "temperature": 0.0, "reasoning_effort": "low", "llm_kwargs": {"timeout": 600}}
    before = {**extra, "llm_kwargs": dict(extra["llm_kwargs"])}
    assert endpoint.harbor_agent(env=ENV, extra_kwargs=extra)["kwargs"] == {
        "api_base": "https://api.anthropic.com",
        "llm_kwargs": {"extra_headers": {"anthropic-workspace-id": "fake-workspace-value"}, "timeout": 600},
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_turns": 50,
    }
    assert extra == before  # the caller's dict is left alone

    # one level deep, not two: headers given this way replace the endpoint's headers
    other_headers = {"llm_kwargs": {"extra_headers": {"x-other": "value"}}}
    assert endpoint.harbor_agent(env=ENV, extra_kwargs=other_headers)["kwargs"]["llm_kwargs"] == {
        "extra_headers": {"x-other": "value"}
    }


def test_an_endpoint_without_a_base_url_sends_none():
    assert "api_base" not in anthropic_endpoint(base_url=None).harbor_agent(env=ENV)["kwargs"]
    assert "base_url" not in openai_endpoint(base_url=None).harbor_agent(env={})


def test_changing_the_agent_config_does_not_change_the_endpoint():
    endpoint = openai_endpoint(sampling={"stop": ["END"]}, extra_headers={"x-team": "blue"})
    agent = endpoint.harbor_agent(env={})
    agent["kwargs"]["stop"].append("MORE")
    agent["kwargs"]["llm_kwargs"]["extra_headers"]["x-new"] = "1"
    assert endpoint.sampling == {"stop": ["END"]} and endpoint.extra_headers == {"x-team": "blue"}
    assert route_free(endpoint.harbor_agent(env={})["kwargs"]) == {
        "llm_kwargs": {"extra_headers": {"x-team": "blue"}},
        "stop": ["END"],
    }


def test_harbor_agent_refuses_to_build_a_config_when_a_header_variable_is_missing():
    with pytest.raises(MissingEnvError, match="ANTHROPIC_WORKSPACE_ID"):
        anthropic_endpoint().harbor_agent(env={"ANTHROPIC_API_KEY": "fake-key-value"})


@pytest.mark.parametrize(
    "endpoint",
    [anthropic_endpoint(sampling={"temperature": 0.2}), openai_endpoint(effort="high")],
    ids=["anthropic", "openai-compatible"],
)
def test_harbor_reads_the_agent_config_as_written(endpoint):
    from harbor.models.trial.config import AgentConfig  # a plain pydantic model: nothing is run

    agent = endpoint.harbor_agent(env=ENV)
    assert set(agent) <= set(AgentConfig.model_fields)
    parsed = AgentConfig.model_validate(agent)
    assert {name: getattr(parsed, name) for name in agent} == agent


# ---- registry ----------------------------------------------------------------------------------------------

ONE_HOST = """\
version: 1
endpoints:
  hosta/open-model:
    model: accounts/hosta/models/open-model
    provider: hosta
    maker: some-lab
    litellm_model: openai/accounts/hosta/models/open-model
    api_format: openai_chat_completions
    base_url: https://api.hosta.example/v1
    key_env: HOSTA_API_KEY
    prices: {input: 0.6, output: 2.4, cache_read: null, cache_write: null}
    quantization: fp8
    released: '2026-01-31'
"""


def write_registry(folder: Path, text: str = ONE_HOST) -> Path:
    path = folder / "endpoints.yaml"
    path.write_text(text)
    return path


def test_the_repository_registry_has_every_endpoint_priced(registry):
    assert any(e.provider == "anthropic" for e in registry.values())
    for endpoint_id, endpoint in registry.items():
        assert endpoint.id == endpoint_id
        assert endpoint.prices is not None and endpoint.prices.input > 0 and endpoint.prices.output > 0
        if endpoint.provider == "anthropic":  # release dates are required for Anthropic entries
            assert isinstance(endpoint.released, date)
    if "anthropic/claude-haiku-5-5" in registry:
        haiku_tiers = registry["anthropic/claude-haiku-5-5"].prices.tiers
        assert [tier.above_prompt_tokens for tier in haiku_tiers] == [100_000]


def test_load_endpoints_reads_a_given_file_and_fills_in_defaults(tmp_path):
    loaded = load_endpoints(write_registry(tmp_path))
    assert list(loaded) == ["hosta/open-model"]
    endpoint = loaded["hosta/open-model"]
    assert endpoint == openai_endpoint(maker="some-lab", quantization="fp8", released=date(2026, 1, 31))
    assert (endpoint.extra_headers, endpoint.sampling, endpoint.effort) == ({}, {}, None)
    assert (endpoint.reference, endpoint.verified, endpoint.max_concurrency) == (False, None, None)


def test_the_registry_folder_is_the_repositorys_unless_the_environment_names_another(tmp_path, monkeypatch):
    monkeypatch.delenv(REGISTRY_ENV, raising=False)
    assert registry_dir() == Path(scorereceipt.__file__).resolve().parents[1] / "registry"
    write_registry(tmp_path)
    monkeypatch.setenv(REGISTRY_ENV, str(tmp_path))
    assert registry_dir() == tmp_path
    assert list(load_endpoints()) == ["hosta/open-model"]


@pytest.mark.parametrize(
    ("change", "complaint"),
    [
        (("quantization: fp8", "qauntization: fp8"), "qauntization"),  # a misspelt field
        (("    key_env: HOSTA_API_KEY\n", ""), "key_env"),  # a missing field
        (("openai_chat_completions", "openai_chat"), "api_format"),  # an unknown API format
    ],
    ids=["unknown-key", "missing-field", "bad-value"],
)
def test_an_invalid_entry_is_refused_with_the_file_and_the_entry_named(tmp_path, change, complaint):
    path = write_registry(tmp_path, ONE_HOST.replace(*change))
    with pytest.raises(ValueError, match=complaint) as caught:
        load_endpoints(path)
    assert str(path) in str(caught.value) and "hosta/open-model" in str(caught.value)


@pytest.mark.parametrize("text", ["", "- not\n- a mapping\n", "version: 1\n", "endpoints: [a, b]\n"])
def test_a_file_without_an_endpoints_mapping_is_refused(tmp_path, text):
    with pytest.raises(ValueError, match="endpoints"):
        load_endpoints(write_registry(tmp_path, text))


def test_the_registry_is_a_read_only_mapping_keyed_by_endpoint_id():
    first, second = openai_endpoint(), anthropic_endpoint()
    registry = EndpointRegistry([first, second])
    assert isinstance(registry, Mapping) and len(registry) == 2
    assert list(registry) == [first.id, second.id]  # the order given
    assert registry[second.id] is second and second.id in registry
    assert registry.get("nobody/nothing") is None
    assert EndpointRegistry({first.id: first, second.id: second}) == registry  # a mapping works as well
    with pytest.raises(TypeError):
        registry["new/id"] = first


def test_match_finds_an_endpoint_by_the_registrys_provider_and_model(hosts):
    assert hosts.match(provider="anthropic", model="claude-test").id == "anthropic/claude-test"
    assert hosts.match(provider="hosta", model="accounts/hosta/models/open-model").id == "hosta/open-model"
    assert hosts.match(provider="anthropic", model="claude-other") is None
    assert hosts.match(provider="someone-else", model="claude-test") is None
    assert hosts.match(provider=None, model=None) is None  # an oracle run has no model


def test_match_compares_base_urls_ignoring_a_trailing_slash(hosts):
    claude = {"provider": "anthropic", "model": "claude-test"}
    for url in ("https://api.anthropic.com", "https://api.anthropic.com/"):
        assert hosts.match(**claude, base_url=url).id == "anthropic/claude-test"
    assert hosts.match(**claude, base_url="https://proxy.example") is None
    on_hostc = {"provider": "hostc", "model": "org/open-model"}  # the registry's URL ends with a slash
    assert hosts.match(**on_hostc, base_url="https://api.hostc.example/v1").id == "hostc/open-model"


def test_match_understands_the_names_harbor_records(hosts):
    # Harbor stores LiteLLM's split of the model name: "openai" + the host's model id for these hosts.
    recorded = {"provider": "openai", "model": "org/open-model"}
    assert hosts.match(**recorded, base_url="https://api.hostb.example/v1").id == "hostb/open-model"
    assert hosts.match(**recorded, base_url="https://api.hostc.example/v1").id == "hostc/open-model"
    assert hosts.match(**recorded) is None  # two hosts fit and nothing tells them apart
    assert hosts.match(provider="openai", model="accounts/hosta/models/open-model").id == "hosta/open-model"
    assert hosts.match(provider=None, model="claude-test").id == "anthropic/claude-test"  # provider unknown


def test_match_finds_the_endpoint_of_a_pilot_trial(fixture_registry):
    registry = fixture_registry
    pilot = {"provider": "anthropic", "model": "claude-sonnet-5-5", "base_url": "https://api.anthropic.com"}
    assert registry.match(**pilot) is registry["anthropic/claude-sonnet-5-5"]


def test_for_model_lists_every_endpoint_serving_a_model(hosts):
    by_shared_name = [endpoint.id for endpoint in hosts.for_model("open-model")]
    assert by_shared_name == ["hosta/open-model", "hostb/open-model", "hostc/open-model"]
    by_api_id = [endpoint.id for endpoint in hosts.for_model("org/open-model")]
    assert by_api_id == ["hostb/open-model", "hostc/open-model"]
    assert hosts.for_model("claude-test") == [hosts["anthropic/claude-test"]]
    assert hosts.for_model("unknown-model") == []


# ---- environment check -------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ANTHROPIC_BASE_URL", "ANTHROPIC_API_BASE", "ANTHROPIC_AUTH_TOKEN"])
def test_check_environment_reports_a_misrouting_variable_by_name_and_never_by_value(name):
    problems = check_environment({name: "fake-secret-value", "ANTHROPIC_API_KEY": "fake-key-value"})
    assert len(problems) == 1 and name in problems[0]
    assert "fake-secret-value" not in problems[0] and "fake-key-value" not in problems[0]


def test_check_environment_reports_every_problem():
    assert len(check_environment(dict.fromkeys(MISROUTING_VARIABLES, "fake-secret-value"))) == 3


def test_check_environment_is_quiet_when_the_variables_are_unset_or_empty(monkeypatch):
    assert check_environment({}) == []
    assert check_environment({"ANTHROPIC_BASE_URL": "", "ANTHROPIC_API_KEY": "fake-key-value"}) == []
    for name in MISROUTING_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    assert check_environment() == []  # no mapping given: the process environment
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "fake-secret-value")
    assert len(check_environment()) == 1
    assert check_environment({}) == []  # a mapping that is given is the only one read, even if empty
