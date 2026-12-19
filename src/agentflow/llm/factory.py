"""Select a provider from settings. The fake needs a script, so callers pass it in."""

from __future__ import annotations

from agentflow.config import Settings
from agentflow.llm.base import LLMProvider
from agentflow.llm.fake import ScriptedModel

DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-4o-mini"}


def build_provider(settings: Settings, fake: ScriptedModel | None = None) -> LLMProvider:
    if settings.provider == "fake":
        if fake is None:
            raise ValueError("provider=fake requires a ScriptedModel (see agentflow.demo_script)")
        return fake
    model = settings.model or DEFAULT_MODELS[settings.provider]
    if settings.provider == "anthropic":
        from agentflow.llm.anthropic_provider import AnthropicProvider

        if settings.anthropic_api_key is None:
            raise ValueError("ANTHROPIC_API_KEY is not set")
        return AnthropicProvider(
            settings.anthropic_api_key.get_secret_value(),
            model,
            timeout_s=settings.llm_timeout_s,
            price_in=settings.price_in_per_mtok,
            price_out=settings.price_out_per_mtok,
        )
    from agentflow.llm.openai_provider import OpenAIProvider

    if settings.openai_api_key is None:
        raise ValueError("OPENAI_API_KEY is not set")
    return OpenAIProvider(
        settings.openai_api_key.get_secret_value(),
        model,
        timeout_s=settings.llm_timeout_s,
        price_in=settings.price_in_per_mtok,
        price_out=settings.price_out_per_mtok,
    )
