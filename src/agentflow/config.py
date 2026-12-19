"""Typed configuration. Every limit that protects cost or safety is configurable and has a hard default."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_key_path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "agentflow" / "checkpoint.key"


class Settings(BaseSettings):
    """Environment-driven settings (prefix AGENTFLOW_; provider keys use their standard names)."""

    model_config = SettingsConfigDict(env_prefix="AGENTFLOW_", env_file=".env", extra="ignore")

    provider: Literal["fake", "anthropic", "openai"] = "fake"
    model: str | None = None
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    price_in_per_mtok: float = Field(default=0.0, ge=0)
    price_out_per_mtok: float = Field(default=0.0, ge=0)
    allow_zero_price: bool = False  # opt in to a real provider with prices 0 (cost budget then never fires)
    trace: bool = False  # AGENTFLOW_TRACE=1: print JSON trace events to stderr in the CLI
    llm_timeout_s: float = Field(default=60.0, gt=0)
    llm_retries: int = Field(default=2, ge=0, le=5)  # we own the loop; SDK-internal retries are off
    llm_retry_backoff_s: float = Field(default=0.5, ge=0)
    max_output_tokens: int = Field(default=1024, ge=64)

    # Budget: hard caps checked before every model/tool call.
    max_steps: int = Field(default=12, ge=1)
    max_tool_calls: int = Field(default=20, ge=1)
    max_total_tokens: int = Field(default=40_000, ge=1)
    max_cost_usd: float = Field(default=0.50, gt=0)

    # Resilience
    max_step_retries: int = Field(default=1, ge=0)
    max_format_retries: int = Field(default=2, ge=0)
    max_tool_turns: int = Field(default=4, ge=1)
    tool_timeout_s: float = Field(default=10.0, gt=0)
    tool_retries: int = Field(default=1, ge=0)
    loop_threshold: int = Field(default=3, ge=2)
    max_revisions: int = Field(default=2, ge=0)
    max_plan_steps: int = Field(default=5, ge=1)

    # Paths
    db_path: Path = Path("data/sample.db")
    mcp_max_rows: int = Field(default=50, ge=1, le=500)
    checkpoint_path: Path = Path("data/checkpoints.sqlite")
    output_dir: Path = Path("outputs")

    # Approval integrity: HMAC key for the checkpoint seal. Env key wins; else a generated 0600 key file
    # kept OUTSIDE the data dir (so a writer of the checkpoint file does not automatically get the key).
    checkpoint_key: SecretStr | None = None
    checkpoint_key_path: Path = Field(default_factory=_default_key_path)

    @model_validator(mode="after")
    def _loop_threshold_above_retries(self) -> Settings:
        """Retries revisit the same route; if the loop detector fired first, retries could never run."""
        if self.loop_threshold <= self.max_step_retries + 1:
            raise ValueError("loop_threshold must exceed max_step_retries + 1")
        return self
