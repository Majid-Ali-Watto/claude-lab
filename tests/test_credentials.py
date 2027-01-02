import json
import stat
import time

import pytest

from claude_lab.credentials import read_oauth_token, sync_token, upsert_env_var
from claude_lab.errors import CredentialsError


def write_creds(path, token="sk-ant-oat-abcdef123456", expires_in_ms=3_600_000):
    path.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": token,
                    "expiresAt": time.time() * 1000 + expires_in_ms,
                    "subscriptionType": "pro",
                }
            }
        )
    )
    return path


def test_reads_token(tmp_path):
    token = read_oauth_token(write_creds(tmp_path / "c.json"))
    assert token.access_token.startswith("sk-ant-oat") and token.subscription == "pro" and not token.expired


def test_missing_file(tmp_path):
    with pytest.raises(CredentialsError, match="claude-lab login"):
        read_oauth_token(tmp_path / "none.json")


def test_file_without_token(tmp_path):
    (tmp_path / "c.json").write_text("{}")
    with pytest.raises(CredentialsError):
        read_oauth_token(tmp_path / "c.json")


def test_upsert_keeps_other_lines_and_replaces_existing(tmp_path):
    env = tmp_path / ".env"
    env.write_text("LAB_FEATURE=sdk\nCLAUDE_CODE_OAUTH_TOKEN=old\n# note\n")
    upsert_env_var(env, "CLAUDE_CODE_OAUTH_TOKEN", "new")
    assert env.read_text() == "LAB_FEATURE=sdk\nCLAUDE_CODE_OAUTH_TOKEN=new\n# note\n"


def test_sync_writes_owner_only_file_and_never_returns_the_token(tmp_path):
    creds = write_creds(tmp_path / "c.json", token="sk-ant-oat-SECRETSECRETSECRET")
    env = tmp_path / ".env"
    status = sync_token(env, creds)
    assert "CLAUDE_CODE_OAUTH_TOKEN=sk-ant-oat-SECRETSECRETSECRET" in env.read_text()
    assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert "SECRETSECRET" not in status


def test_expired_token_is_flagged(tmp_path):
    status = sync_token(tmp_path / ".env", write_creds(tmp_path / "c.json", expires_in_ms=-1000))
    assert "expired" in status


def test_awaitdecision_token_is_copied_and_masked(tmp_path):
    from claude_lab.credentials import sync_awaitdecision_token

    token_file = tmp_path / "mcp-token"
    token_file.write_text("abcdefghijklmnopqrstuvwxyz0123456789ABCDEFG\n")
    env = tmp_path / ".env"
    env.write_text("LAB_FEATURE=sdk\n")
    status = sync_awaitdecision_token(env, token_file)
    assert "AWAITDECISION_TOKEN=abcdefghijklmnopqrstuvwxyz0123456789ABCDEFG" in env.read_text()
    assert "LAB_FEATURE=sdk" in env.read_text() and "mnopqrstuvwxyz" not in status
    assert stat.S_IMODE(env.stat().st_mode) == 0o600


def test_awaitdecision_token_errors(tmp_path):
    from claude_lab.credentials import sync_awaitdecision_token

    with pytest.raises(CredentialsError, match="--token-file"):
        sync_awaitdecision_token(tmp_path / ".env", tmp_path / "missing")
    (tmp_path / "empty").write_text("\n")
    with pytest.raises(CredentialsError, match="empty"):
        sync_awaitdecision_token(tmp_path / ".env", tmp_path / "empty")
