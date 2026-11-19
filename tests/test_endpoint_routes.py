"""Request shaping per route: OpenAI-compatible hosts get prices, limits and an output budget; pins go in extra_body."""
from __future__ import annotations

import asyncio

import litellm
import pytest

from scorereceipt.probes.base import EndpointClient


@pytest.fixture(scope="module")
def reg(fixture_registry):
    return fixture_registry


def test_openai_route_carries_prices_limits_and_budget(reg):
    ep = reg["hostb/open-model"]
    kw = ep.harbor_agent("terminus-2")["kwargs"]
    info = kw["model_info"]
    assert info["input_cost_per_token"] == pytest.approx(ep.prices.input / 1e6)
    assert info["output_cost_per_token"] == pytest.approx(ep.prices.output / 1e6)
    assert info["max_input_tokens"] == ep.context_tokens - ep.output_budget()
    assert kw["llm_call_kwargs"]["max_tokens"] == ep.output_budget()


def test_native_and_anthropic_routes_get_no_model_info(reg):
    for eid in ("hostb-native/open-model", "anthropic/claude-sonnet-5-5"):
        kw = reg[eid].harbor_agent("terminus-2", env={"ANTHROPIC_WORKSPACE_ID": "workspace-test-0000"})["kwargs"]
        assert "model_info" not in kw and "llm_call_kwargs" not in kw


def test_pins_travel_in_extra_body(reg):
    ep = reg["router/pinned-model"]
    assert ep.extra_body["provider"]["only"] == ["example-host/fp4"]
    kw = ep.harbor_agent("terminus-2")["kwargs"]
    assert kw["llm_call_kwargs"]["extra_body"] == ep.extra_body


def test_probe_client_sends_extra_body(reg, monkeypatch):
    seen = {}

    async def fake(**req):
        seen.update(req)
        return litellm.ModelResponse(model="x", choices=[{"message": {"role": "assistant", "content": "ok"},
                                                           "finish_reason": "stop"}],
                                     usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12})

    monkeypatch.setattr(litellm, "acompletion", fake)
    ep = reg["router/pinned-model"]
    asyncio.run(EndpointClient(ep, env={ep.key_env: "test-key-not-real"}).chat([{"role": "user", "content": "hi"}],
                                                                             max_tokens=8))
    assert seen["extra_body"]["provider"]["only"] == ["example-host/fp4"]
