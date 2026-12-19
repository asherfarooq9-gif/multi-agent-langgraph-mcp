"""Provider-neutral request/response types.

The agents speak a small JSON text protocol instead of each vendor's native tool-calling, so the
same graph logic runs on the fake and on every real provider.
"""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class LLMRequest(BaseModel):
    """`purpose` names the calling agent; the fake model keys its script on it."""

    purpose: str
    system: str
    messages: list[Message]
    max_tokens: int = 1024


class LLMResponse(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str
    estimated: bool = False  # True when the provider reported no usage and we charged an estimate


class TransientLLMError(Exception):
    """A provider failure worth retrying (timeout, connection reset, 429, 5xx). The caller owns the retry loop
    so that every attempt is charged to the budget; SDK-internal retries are switched off."""


def estimate_tokens(text: str) -> int:
    """Deliberately pessimistic (~3 chars/token): used when real usage is unknown, so budgets err toward stopping."""
    return max(1, -(-len(text) // 3))


def request_text(request: LLMRequest) -> str:
    return request.system + "".join(m.content for m in request.messages)


class LLMProvider(Protocol):
    name: str

    async def complete(self, request: LLMRequest) -> LLMResponse: ...


def compute_cost(input_tokens: int, output_tokens: int, price_in: float, price_out: float) -> float:
    """Prices are USD per million tokens and come from config; we never hard-code vendor prices."""
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
