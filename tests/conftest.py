import pytest

from claude_lab.config import Feature, Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """Tests never see the developer's real keys or .env (Settings reads .env from the working directory)."""
    monkeypatch.chdir(tmp_path)
    lab = ("LAB_FEATURE", "LAB_MODEL", "LAB_MODE")
    for var in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "AWAITDECISION_TOKEN", *lab):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def messages_settings():
    return Settings(_env_file=None, lab_feature=Feature.MESSAGES_API)


@pytest.fixture
def sdk_settings():
    return Settings(_env_file=None, lab_feature=Feature.SDK, claude_code_oauth_token="oauth-token-1234567890")


@pytest.fixture
def no_sleep():
    waits: list[float] = []
    return waits.append
