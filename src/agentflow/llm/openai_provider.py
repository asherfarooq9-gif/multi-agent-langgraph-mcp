"""OpenAI provider. UNTESTED in CI: needs OPENAI_API_KEY and network access to api.openai.com."""

from __future__ import annotations

import logging

import openai

from agentflow.llm.base import (
    LLMRequest,
    LLMResponse,
    TransientLLMError,
    compute_cost,
    estimate_tokens,
    request_text,
)

log = logging.getLogger("agentflow.llm")
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str, *, timeout_s: float, price_in: float, price_out: float) -> None:
        self._client = openai.AsyncOpenAI(api_key=api_key, timeout=timeout_s, max_retries=0)
        self._model = model
        self._price_in = price_in
        self._price_out = price_out

    async def complete(self, request: LLMRequest) -> LLMResponse:
        messages: list[dict[str, str]] = [{"role": "system", "content": request.system}]
        messages.extend({"role": m.role, "content": m.content} for m in request.messages)
        try:
            resp = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,  # type: ignore[arg-type]
                max_completion_tokens=request.max_tokens,
            )
        except (openai.APIConnectionError, openai.APIStatusError) as exc:
            if isinstance(exc, openai.APIConnectionError) or exc.status_code in RETRYABLE_STATUS:
                raise TransientLLMError(type(exc).__name__) from exc
            raise
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        estimated = usage is None
        if usage is None:
            # Never let a missing `usage` mean "free": charge a pessimistic estimate and say so.
            in_tok, out_tok = estimate_tokens(request_text(request)), estimate_tokens(text)
            log.warning("OpenAI response had no usage; charging an estimate of %d in / %d out tokens", in_tok, out_tok)
        else:
            in_tok, out_tok = usage.prompt_tokens, usage.completion_tokens
        return LLMResponse(
            text=text,
            estimated=estimated,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=compute_cost(in_tok, out_tok, self._price_in, self._price_out),
            model=resp.model,
        )
