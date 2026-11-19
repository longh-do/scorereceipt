"""The guarded terminus-2: refusal guard, reply-loop guard and cost ceiling, driven by scripted replies."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from harbor.agents.installed.base import AgentSafetyRefusalError
from harbor.agents.terminus_2.terminus_2 import Terminus2

from scorereceipt.agents import guarded
from scorereceipt.agents.guarded import AgentReplyLoopError, BudgetExceededError, GuardedTerminus2
from scorereceipt.collect import failure_cause


def agent(max_empty: int = 3, max_parse: int = 25, ceiling: float | None = None) -> GuardedTerminus2:
    """A guarded agent without terminus-2's own set-up (only the guard's state is used here)."""
    a = object.__new__(GuardedTerminus2)
    a._guard_max_empty, a._guard_max_parse_errors, a._guard_cost_ceiling = max_empty, max_parse, ceiling
    a._guard_empty_streak = a._guard_empty_total = a._guard_parse_streak = 0
    return a


def scripted(monkeypatch, replies: list[tuple[str, str]], cost_per_call: float = 0.0):
    """terminus-2's interaction returns (commands, done, feedback, analysis, plan, response); script the last two
    that matter: the reply text and terminus-2's parse feedback."""
    chat = SimpleNamespace(total_cost=0.0)
    queue = list(replies)

    async def fake(self, chat_, prompt, original_instruction="", session=None):
        text, feedback = queue.pop(0)
        chat_.total_cost += cost_per_call
        response = SimpleNamespace(content=text, usage=SimpleNamespace(completion_tokens=len(text)))
        return [], False, feedback, "", "", response

    monkeypatch.setattr(Terminus2, "_handle_llm_interaction", fake)
    return chat


def drive(a: GuardedTerminus2, chat, n: int) -> None:
    for _ in range(n):
        asyncio.run(a._handle_llm_interaction(chat, "prompt"))


def test_three_empty_replies_in_a_row_end_the_trial_as_a_refusal(monkeypatch):
    bad = ("", "ERROR: No valid JSON object found")
    chat = scripted(monkeypatch, [bad, bad, ('{"ok": 1}', ""), bad, bad, bad])
    a = agent()
    drive(a, chat, 5)  # two empties, a reply with text resets the count, two more
    with pytest.raises(AgentSafetyRefusalError, match="3 consecutive empty"):
        drive(a, chat, 1)


def test_a_run_of_unparseable_replies_ends_the_trial_without_stopping_the_job(monkeypatch):
    garbage = ("I will now run the command ls", "ERROR: No valid JSON object found")
    chat = scripted(monkeypatch, [garbage] * 4 + [('{"commands": []}', "")] + [garbage] * 5)
    a = agent(max_parse=5)
    drive(a, chat, 9)  # four, then a parsed reply resets, then four more
    with pytest.raises(AgentReplyLoopError, match="5 consecutive replies"):
        drive(a, chat, 1)


def test_warnings_alone_do_not_count_as_unparseable(monkeypatch):
    chat = scripted(monkeypatch, [('{"commands": []}', "WARNINGS: extra text after JSON")] * 30)
    drive(agent(max_parse=5), chat, 30)


def test_the_cost_ceiling_stops_a_trial_and_counts_as_a_model_side_failure(monkeypatch):
    chat = scripted(monkeypatch, [('{"commands": []}', "")] * 5, cost_per_call=0.3)
    a = agent(ceiling=1.0)
    drive(a, chat, 3)  # $0.90
    with pytest.raises(BudgetExceededError) as stop:
        drive(a, chat, 1)
    assert failure_cause("BudgetExceededError", str(stop.value)) == "agent_exhausted_budget"
    assert failure_cause("AgentReplyLoopError") == "agent_exhausted_budget"


def test_limits_come_from_the_environment(monkeypatch):
    monkeypatch.setenv(guarded.ENV_MAX_PARSE_ERRORS, "7")
    assert guarded._env_number(guarded.ENV_MAX_PARSE_ERRORS, int, guarded.DEFAULT_MAX_PARSE_ERRORS) == 7
    monkeypatch.delenv(guarded.ENV_MAX_PARSE_ERRORS)
    assert guarded._env_number(guarded.ENV_MAX_PARSE_ERRORS, int, guarded.DEFAULT_MAX_PARSE_ERRORS) == 25
