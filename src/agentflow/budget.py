"""Hard step/tool/token/cost budget.

State holds cumulative `Usage` (so it survives checkpoint/resume). Each node uses a
`BudgetTracker` seeded from state and returns only its *delta*; a reducer adds deltas up.
Limits are checked BEFORE every call, so call counts are hard caps; tokens/cost can overshoot by
at most the single call already in flight (we cannot know a response's size in advance).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

from agentflow.config import Settings
from agentflow.llm.base import LLMResponse


class Usage(TypedDict):
    steps: int
    tool_calls: int
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float


def zero_usage() -> Usage:
    return Usage(steps=0, tool_calls=0, llm_calls=0, input_tokens=0, output_tokens=0, cost_usd=0.0)


def add_usage(a: Usage | None, b: Usage | None) -> Usage:
    """LangGraph reducer: sum two usage dicts."""
    a, b = a or zero_usage(), b or zero_usage()
    return Usage(
        steps=a["steps"] + b["steps"],
        tool_calls=a["tool_calls"] + b["tool_calls"],
        llm_calls=a["llm_calls"] + b["llm_calls"],
        input_tokens=a["input_tokens"] + b["input_tokens"],
        output_tokens=a["output_tokens"] + b["output_tokens"],
        cost_usd=round(a["cost_usd"] + b["cost_usd"], 8),
    )


@dataclass(frozen=True)
class Limits:
    max_steps: int
    max_tool_calls: int
    max_total_tokens: int
    max_cost_usd: float

    @classmethod
    def from_settings(cls, s: Settings) -> Limits:
        return cls(s.max_steps, s.max_tool_calls, s.max_total_tokens, s.max_cost_usd)


class BudgetExceeded(Exception):
    def __init__(self, metric: str, used: float, limit: float) -> None:
        super().__init__(f"budget exceeded: {metric} {used} >= limit {limit}")
        self.metric = metric


class BudgetTracker:
    def __init__(self, limits: Limits, base: Usage | None) -> None:
        self._limits = limits
        self._base = base or zero_usage()
        self.delta = zero_usage()

    def total(self) -> Usage:
        return add_usage(self._base, self.delta)

    def check(self) -> None:
        """Raise if a limit is already reached and the next call must not start.

        Tool calls are gated in `charge_tool` (before incrementing); here they only fail when
        exceeded, so a run that used exactly its tool-call cap can still make model calls."""
        t, lim = self.total(), self._limits
        if t["steps"] > lim.max_steps:
            raise BudgetExceeded("steps", t["steps"], lim.max_steps)
        if t["tool_calls"] > lim.max_tool_calls:
            raise BudgetExceeded("tool_calls", t["tool_calls"], lim.max_tool_calls)
        tokens = t["input_tokens"] + t["output_tokens"]
        if tokens >= lim.max_total_tokens:
            raise BudgetExceeded("tokens", tokens, lim.max_total_tokens)
        if t["cost_usd"] >= lim.max_cost_usd:
            raise BudgetExceeded("cost_usd", t["cost_usd"], lim.max_cost_usd)

    def charge_step(self) -> None:
        self.delta["steps"] += 1
        self.check()

    def charge_tool(self) -> None:
        self.check()
        used = self.total()["tool_calls"]
        if used >= self._limits.max_tool_calls:
            raise BudgetExceeded("tool_calls", used, self._limits.max_tool_calls)
        self.delta["tool_calls"] += 1

    def charge_llm(self, resp: LLMResponse) -> None:
        self.delta["llm_calls"] += 1
        self.delta["input_tokens"] += resp.input_tokens
        self.delta["output_tokens"] += resp.output_tokens
        self.delta["cost_usd"] = round(self.delta["cost_usd"] + resp.cost_usd, 8)

    def charge_failed_attempt(self, input_tokens: int, cost_usd: float) -> None:
        """A model attempt that errored: it may still have been billed, so charge an estimate."""
        self.delta["llm_calls"] += 1
        self.delta["input_tokens"] += input_tokens
        self.delta["cost_usd"] = round(self.delta["cost_usd"] + cost_usd, 8)
