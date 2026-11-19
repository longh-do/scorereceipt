"""terminus-2 with three guards against runaway spend.

Why this exists. Harbor 0.25.0's terminus-2 has no handling for a model that returns an EMPTY reply. Claude 5.x
models can decline a request on safety grounds (for example on security-themed tasks); the reply then carries no
text. terminus-2 answers "No valid JSON found in response ... please fix", the model declines again, and the
loop continues until the task's time limit. Because a declined request does not write to the prompt cache, every
turn is priced in full for a growing prompt. Measured on 2026-11-12: one Sonnet 5.5 trial of
``terminal-bench/vulnerable-secret`` made 622 such calls in 15 minutes (LiteLLM priced them at $44; Anthropic does
not bill refusals in the 'cyber' category). Shortly after such a burst the API organization was disabled, so a
loop of declined requests is a risk to the account, not only to the budget: keep the limit low.

What it changes. Nothing for a trial that is making progress. The class is terminus-2 (same prompts, parser,
defaults, name and version) plus:

* **Refusal guard.** After ``SCORERECEIPT_MAX_EMPTY_REPLIES`` consecutive empty replies (default 3; a reply with
  any text resets the count) the run stops with Harbor's ``AgentSafetyRefusalError``. Harbor does not retry that
  error and still runs the verifier, so the trial is a scored failure flagged as a refusal: the same score the
  loop would have produced at the time limit, without the bill.
* **Reply-loop guard.** After ``SCORERECEIPT_MAX_PARSE_ERRORS`` consecutive replies that terminus-2 cannot parse
  (default 25; a parsed reply resets the count) the run stops with ``AgentReplyLoopError``: the model has stopped
  producing actions, so the trial is a scored failure, as at the time limit. (Seen 2026-11-18: Haiku 5.5 sent 43
  unparseable replies in a row on ``gcode-to-text``.) Only this trial stops; the job goes on.
* **Cost ceiling.** If ``SCORERECEIPT_TRIAL_COST_CEILING_USD`` is set, the run stops with ``BudgetExceededError``
  once the trial's own model cost passes it. Harbor does not retry it; the collector counts it as a scored
  model-side failure, like a time-out. Set it far above a normal trial's cost so that it only catches loops.

Use it through Harbor's custom-agent path, in a JobConfig::

    {"import_path": "scorereceipt.agents.guarded:GuardedTerminus2", "model_name": "anthropic/claude-sonnet-5-5",
     "kwargs": {...the same kwargs terminus-2 takes...}}

Trials report ``agent`` "terminus-2" with the stock version; the job's ``config.json`` shows the import path.
"""
from __future__ import annotations

import os

from harbor.agents.installed.base import AgentSafetyRefusalError
from harbor.agents.terminus_2.terminus_2 import Terminus2

DEFAULT_MAX_EMPTY_REPLIES = 3
DEFAULT_MAX_PARSE_ERRORS = 25
ENV_MAX_EMPTY = "SCORERECEIPT_MAX_EMPTY_REPLIES"
ENV_COST_CEILING = "SCORERECEIPT_TRIAL_COST_CEILING_USD"
ENV_MAX_PARSE_ERRORS = "SCORERECEIPT_MAX_PARSE_ERRORS"
# Old names, still read when the new ones are unset.
LEGACY_ENV = {ENV_MAX_EMPTY: "AGENTAUDIT_MAX_EMPTY_REPLIES", ENV_COST_CEILING: "AGENTAUDIT_TRIAL_COST_CEILING_USD"}


class BudgetExceededError(Exception):
    """The trial's own model cost passed the configured ceiling. (Harbor's error table knows this name.)"""


class AgentReplyLoopError(Exception):
    """The model sent too many replies in a row that terminus-2 could not parse."""


def _env_number(name: str, cast, default):
    raw = (os.environ.get(name, "").strip() or os.environ.get(LEGACY_ENV.get(name, ""), "")).strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        return default


class GuardedTerminus2(Terminus2):
    """terminus-2 that stops on a run of empty replies or on a per-trial cost ceiling. See the module docstring."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._guard_max_empty: int = _env_number(ENV_MAX_EMPTY, int, DEFAULT_MAX_EMPTY_REPLIES)
        self._guard_cost_ceiling: float | None = _env_number(ENV_COST_CEILING, float, None)
        self._guard_max_parse_errors: int = _env_number(ENV_MAX_PARSE_ERRORS, int, DEFAULT_MAX_PARSE_ERRORS)
        self._guard_empty_streak = 0
        self._guard_empty_total = 0
        self._guard_parse_streak = 0

    async def _handle_llm_interaction(self, chat, prompt, original_instruction="", session=None):
        result = await super()._handle_llm_interaction(chat, prompt, original_instruction, session)
        llm_response, feedback = result[-1], result[2]
        if "ERROR:" in (feedback or ""):
            self._guard_parse_streak += 1
        else:
            self._guard_parse_streak = 0
        if (llm_response.content or "").strip():
            self._guard_empty_streak = 0
        else:
            self._guard_empty_streak += 1
            self._guard_empty_total += 1
            if self._guard_max_empty > 0 and self._guard_empty_streak >= self._guard_max_empty:
                usage = llm_response.usage
                out_tokens = usage.completion_tokens if usage is not None else None
                raise AgentSafetyRefusalError(
                    f"{self._guard_empty_streak} consecutive empty model replies "
                    f"({self._guard_empty_total} in this trial; output tokens of the last one: {out_tokens}). "
                    "The model is declining the task; stopped instead of looping to the time limit."
                )
        if 0 < self._guard_max_parse_errors <= self._guard_parse_streak:
            raise AgentReplyLoopError(
                f"{self._guard_parse_streak} consecutive replies terminus-2 could not parse; stopped instead of "
                "looping to the time limit."
            )
        if self._guard_cost_ceiling is not None and chat.total_cost > self._guard_cost_ceiling:
            raise BudgetExceededError(
                f"trial model cost ${chat.total_cost:.2f} passed the ceiling ${self._guard_cost_ceiling:.2f}"
            )
        return result
