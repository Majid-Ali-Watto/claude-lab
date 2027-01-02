import pytest

from claude_lab.config import Feature, Settings, get_settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """Tests never see the developer's real keys or .env."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LAB_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-config"))
    lab = (
        "LAB_FEATURE",
        "LAB_MODEL",
        "LAB_MODE",
        "LAB_MAX_COST_USD",
        "LAB_AUDIT_LOG",
        "LAB_MCP_TOKEN",
        "LAB_PROXY_TOKEN",
        "LAB_LEAN",
    )
    for var in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "AWAITDECISION_TOKEN", "ENABLE_TOOL_SEARCH", *lab):
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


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
