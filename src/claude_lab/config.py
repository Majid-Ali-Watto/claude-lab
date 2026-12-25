"""Settings read from the environment and the project's .env file.

Two secrets, one switch and two defaults:
  ANTHROPIC_API_KEY        Messages API key. Empty means the mock is used.
  CLAUDE_CODE_OAUTH_TOKEN  Claude subscription token for the Agent SDK.
  LAB_FEATURE              "messages_api" or "sdk": the part that is enabled.
  LAB_MODEL, LAB_MODE      default model and approval mode (`claude-lab model`, `claude-lab mode`).
"""

from enum import StrEnum
from functools import lru_cache

from pydantic import SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from claude_lab.approvals import Mode
from claude_lab.common.models import DEFAULT_MODEL
from claude_lab.errors import FeatureDisabledError, LabError


class Feature(StrEnum):
    MESSAGES_API = "messages_api"
    SDK = "sdk"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    lab_feature: Feature = Feature.MESSAGES_API
    lab_model: str = DEFAULT_MODEL
    lab_mode: Mode = Mode.ASK
    anthropic_api_key: SecretStr | None = None
    claude_code_oauth_token: SecretStr | None = None
    awaitdecision_url: str = "http://localhost:8077/mcp"
    awaitdecision_token: SecretStr | None = None

    @property
    def api_key(self) -> str:
        return self.anthropic_api_key.get_secret_value() if self.anthropic_api_key else ""

    @property
    def sdk_token(self) -> str:
        return self.claude_code_oauth_token.get_secret_value() if self.claude_code_oauth_token else ""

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
        return Settings()
    except ValidationError as exc:
        bad = ", ".join(str(e["loc"][0]) for e in exc.errors())
        raise LabError(f"invalid value for {bad} in .env or the environment; fix it or remove the line") from None
