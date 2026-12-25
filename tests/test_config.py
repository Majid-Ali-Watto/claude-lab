import pytest

from claude_lab.config import Feature, Settings
from claude_lab.errors import FeatureDisabledError


def test_defaults_to_messages_api_with_mock():
    s = Settings(_env_file=None)
    assert s.lab_feature is Feature.MESSAGES_API and s.use_mock


def test_key_turns_mock_off():
    assert not Settings(_env_file=None, anthropic_api_key="sk-ant-x").use_mock


def test_flag_read_from_env(monkeypatch):
    monkeypatch.setenv("LAB_FEATURE", "sdk")
    assert Settings(_env_file=None).lab_feature is Feature.SDK


def test_require_blocks_the_other_feature():
    with pytest.raises(FeatureDisabledError, match="LAB_FEATURE=sdk"):
        Settings(_env_file=None).require(Feature.SDK)


def test_secrets_are_hidden_in_repr():
    s = Settings(_env_file=None, anthropic_api_key="sk-ant-secret-value")
    assert "secret-value" not in repr(s)


def test_bad_value_is_a_lab_error_naming_the_field(monkeypatch):
    from claude_lab.config import get_settings
    from claude_lab.errors import LabError

    monkeypatch.setenv("LAB_MODE", "bogus")
    get_settings.cache_clear()
    with pytest.raises(LabError, match="lab_mode"):
        get_settings()
    get_settings.cache_clear()
