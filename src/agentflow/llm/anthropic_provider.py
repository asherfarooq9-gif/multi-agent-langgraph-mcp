"""Anthropic provider. UNTESTED in CI: needs ANTHROPIC_API_KEY and network access to api.anthropic.com."""

from __future__ import annotations

from typing import cast

import anthropic
from anthropic.types import MessageParam

from agentflow.llm.base import LLMRequest, LLMResponse, TransientLLMError, compute_cost

RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str, *, timeout_s: float, price_in: float, price_out: float) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_s, max_retries=0)
        self._model = model
        self._price_in = price_in
        self._price_out = price_out

    async def complete(self, request: LLMRequest) -> LLMResponse:
        messages = cast("list[MessageParam]", [{"role": m.role, "content": m.content} for m in request.messages])
        try:
            resp = await self._client.messages.create(
                model=self._model,
                max_tokens=request.max_tokens,
                system=request.system,
                messages=messages,
            )
        except (anthropic.APIConnectionError, anthropic.APIStatusError) as exc:
            if isinstance(exc, anthropic.APIConnectionError) or exc.status_code in RETRYABLE_STATUS:
                raise TransientLLMError(type(exc).__name__) from exc
            raise
        text = "".join(block.text for block in resp.content if block.type == "text")
        usage = resp.usage
        return LLMResponse(
            text=text,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=compute_cost(usage.input_tokens, usage.output_tokens, self._price_in, self._price_out),
            model=resp.model,
        )
