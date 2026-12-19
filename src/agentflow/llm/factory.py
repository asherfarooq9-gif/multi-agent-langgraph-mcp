"""Select a provider from settings. The fake needs a script, so callers pass it in."""

from __future__ import annotations

import logging

from agentflow.config import Settings
from agentflow.llm.base import LLMProvider
from agentflow.llm.fake import ScriptedModel

log = logging.getLogger("agentflow.config")
DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-4o-mini"}


def build_provider(settings: Settings, fake: ScriptedModel | None = None) -> LLMProvider:
    if settings.provider == "fake":
        if fake is None:
            raise ValueError("provider=fake requires a ScriptedModel (see agentflow.demo_script)")
        return fake
    key = settings.anthropic_api_key if settings.provider == "anthropic" else settings.openai_api_key
    if key is None:
        raise ValueError(f"{settings.provider.upper()}_API_KEY is not set")
    if settings.price_in_per_mtok == 0 and settings.price_out_per_mtok == 0:
        if not settings.allow_zero_price:
            raise ValueError(
                "token prices are 0, so the max_cost_usd budget could never trigger. Set "
                "AGENTFLOW_PRICE_IN_PER_MTOK and AGENTFLOW_PRICE_OUT_PER_MTOK, or set "
                "AGENTFLOW_ALLOW_ZERO_PRICE=true to run without a cost cap (tokens/steps still capped)."
            )
        log.warning("token prices are 0 (AGENTFLOW_ALLOW_ZERO_PRICE), so max_cost_usd can never trigger")
    model = settings.model or DEFAULT_MODELS[settings.provider]
    if settings.provider == "anthropic":
        from agentflow.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            key.get_secret_value(),
            model,
            timeout_s=settings.llm_timeout_s,
            price_in=settings.price_in_per_mtok,
            price_out=settings.price_out_per_mtok,
        )
    from agentflow.llm.openai_provider import OpenAIProvider

    return OpenAIProvider(
        key.get_secret_value(),
        model,
        timeout_s=settings.llm_timeout_s,
        price_in=settings.price_in_per_mtok,
        price_out=settings.price_out_per_mtok,
    )
