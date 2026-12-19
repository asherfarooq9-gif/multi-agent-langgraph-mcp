"""Deterministic scripted model for offline tests and the default demo.

Why per-purpose queues: a single global script breaks whenever routing changes order. Keying on the
agent (`planner`, `analyst`, ...) keeps each script readable and tests focused on one agent.
Entries may be a string, an Exception to raise, or a callable that sees the request (so a demo
answer can be derived from real tool output instead of being hard-coded).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agentflow.llm.base import LLMRequest, LLMResponse, compute_cost

ScriptItem = str | Exception | Callable[[LLMRequest], str]


class ScriptExhausted(RuntimeError):
    """The graph asked for more model calls than the test/demo scripted: a bug, so fail loudly."""


class ScriptedModel:
    name = "fake"

    def __init__(
        self,
        script: dict[str, list[ScriptItem]],
        *,
        price_in_per_mtok: float = 1.0,
        price_out_per_mtok: float = 1.0,
    ) -> None:
        self._queues = {k: list(v) for k, v in script.items()}
        self._price_in = price_in_per_mtok
        self._price_out = price_out_per_mtok
        self.calls: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        queue = self._queues.get(request.purpose)
        if not queue:
            raise ScriptExhausted(f"no scripted response left for purpose={request.purpose!r}")
        item: Any = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        text = item(request) if callable(item) else item
        in_tok = _estimate_tokens(request.system + "".join(m.content for m in request.messages))
        out_tok = _estimate_tokens(text)
        return LLMResponse(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=compute_cost(in_tok, out_tok, self._price_in, self._price_out),
            model="fake-scripted",
        )

    def remaining(self, purpose: str) -> int:
        return len(self._queues.get(purpose, []))


def _estimate_tokens(text: str) -> int:
    """~4 chars/token heuristic; the fake has no tokenizer, so counts are estimates, not measurements."""
    return max(1, len(text) // 4)
