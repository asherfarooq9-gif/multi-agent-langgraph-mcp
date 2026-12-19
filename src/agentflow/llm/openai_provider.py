"""OpenAI provider. UNTESTED in CI: needs OPENAI_API_KEY and network access to api.openai.com."""

from __future__ import annotations

import openai

from agentflow.llm.base import LLMRequest, LLMResponse, compute_cost


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str, *, timeout_s: float, price_in: float, price_out: float) -> None:
        self._client = openai.AsyncOpenAI(api_key=api_key, timeout=timeout_s, max_retries=2)
        self._model = model
        self._price_in = price_in
        self._price_out = price_out

    async def complete(self, request: LLMRequest) -> LLMResponse:
        messages: list[dict[str, str]] = [{"role": "system", "content": request.system}]
        messages.extend({"role": m.role, "content": m.content} for m in request.messages)
        resp = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,  # type: ignore[arg-type]
            max_completion_tokens=request.max_tokens,
        )
        usage = resp.usage
        in_tok = usage.prompt_tokens if usage else 0
        out_tok = usage.completion_tokens if usage else 0
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=compute_cost(in_tok, out_tok, self._price_in, self._price_out),
            model=resp.model,
        )
