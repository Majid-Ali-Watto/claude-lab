"""Settings read from the environment and the project's .env file.

Two secrets, one switch and a few defaults:
  ANTHROPIC_API_KEY        Messages API key. Empty means the mock is used.
  CLAUDE_CODE_OAUTH_TOKEN  Claude subscription token for the Agent SDK.
  LAB_FEATURE              "messages_api" or "sdk": the part that is enabled.
  LAB_MODEL, LAB_MODE      default model and approval mode (`claude-lab model`, `claude-lab mode`).
  LAB_MAX_COST_USD         spending cap of one command or chat, for both backends.
  LAB_AUDIT_LOG            optional file that records every tool an agent used.
  LAB_LEAN                 "true": agent chats without rarely used tools and connectors, to save tokens.
"""

import os
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, ValidationError, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from claude_lab.approvals import Mode
from claude_lab.common.models import DEFAULT_MODEL
from claude_lab.errors import FeatureDisabledError, LabError

ROOT = Path(__file__).resolve().parents[2]


def env_path() -> Path:
    """The one .env file that is read and written: LAB_ENV_FILE, else the checkout's, else ~/.config/claude-lab/.env.

    Never the current folder's: an untrusted project could then redirect a token through AWAITDECISION_URL.
    """
    if override := os.environ.get("LAB_ENV_FILE"):
        return Path(override).expanduser()
    if (ROOT / "pyproject.toml").is_file():
        return ROOT / ".env"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "claude-lab" / ".env"


class Feature(StrEnum):
    MESSAGES_API = "messages_api"
    SDK = "sdk"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", case_sensitive=False)

    lab_feature: Feature = Feature.MESSAGES_API
    lab_model: str = DEFAULT_MODEL
    lab_mode: Mode = Mode.ASK
    lab_max_cost_usd: float = Field(default=0.50, gt=0)
    lab_audit_log: Path | None = None
    lab_lean: bool = False
    anthropic_api_key: SecretStr | None = None
    claude_code_oauth_token: SecretStr | None = None
    awaitdecision_url: str = "http://localhost:8077/mcp"
    awaitdecision_token: SecretStr | None = None
    lab_mcp_token: SecretStr | None = None
    lab_proxy_token: SecretStr | None = None

    @field_validator(
        "lab_feature", "lab_model", "lab_mode", "lab_max_cost_usd", "lab_audit_log", "lab_lean", mode="before"
    )
    @classmethod
    def _blank_is_default(cls, value: Any, info: ValidationInfo) -> Any:
        """`LAB_MODE=` in .env means "not set"."""
        return cls.model_fields[info.field_name or ""].get_default() if value == "" else value

    @property
    def api_key(self) -> str:
        return self.anthropic_api_key.get_secret_value() if self.anthropic_api_key else ""

    @property
    def sdk_token(self) -> str:
        return self.claude_code_oauth_token.get_secret_value() if self.claude_code_oauth_token else ""

    @property
    def mcp_token(self) -> str:
        return self.lab_mcp_token.get_secret_value() if self.lab_mcp_token else ""

    @property
    def proxy_token(self) -> str:
        return self.lab_proxy_token.get_secret_value() if self.lab_proxy_token else ""

    @property
    def use_mock(self) -> bool:
        """The Messages API falls back to the mock when there is no key."""
        return not self.api_key

    def require(self, feature: Feature) -> None:
        if self.lab_feature != feature:
            raise FeatureDisabledError(
                f"{feature.value} is disabled: LAB_FEATURE={self.lab_feature.value}. "
                f"Set LAB_FEATURE={feature.value} in .env to use it."
            )


@lru_cache
def get_settings() -> Settings:
    try:
        return Settings(_env_file=env_path())  # type: ignore[call-arg]
    except ValidationError as exc:
        bad = ", ".join(str(e["loc"][0]) for e in exc.errors())
        raise LabError(f"invalid value for {bad} in .env or the environment; fix it or remove the line") from None
