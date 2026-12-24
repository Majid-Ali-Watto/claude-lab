"""Copy the Claude subscription token into the project's .env.

Claude Code keeps its login in <config dir>/.credentials.json. The Agent SDK reads the
token from the CLAUDE_CODE_OAUTH_TOKEN environment variable, so this module bridges the two.
The token is never printed, only a masked form.
"""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from claude_lab.common.safety import mask
from claude_lab.errors import CredentialsError

TOKEN_VAR = "CLAUDE_CODE_OAUTH_TOKEN"


def default_credentials_path() -> Path:
    config_dir = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude"))
    return config_dir / ".credentials.json"


@dataclass(frozen=True)
class OAuthToken:
    access_token: str
    expires_at_ms: int | None
    subscription: str | None

    @property
    def expired(self) -> bool:
        return self.expires_at_ms is not None and self.expires_at_ms <= time.time() * 1000


def read_oauth_token(path: Path | None = None) -> OAuthToken:
    path = path or default_credentials_path()
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        raise CredentialsError(f"{path} not found. Run `claude login` first.") from None
    except (OSError, json.JSONDecodeError) as exc:
        raise CredentialsError(f"Cannot read {path}: {exc}") from exc
    oauth = data.get("claudeAiOauth") or {}
    token = oauth.get("accessToken")
    if not token:
        raise CredentialsError(f"No claudeAiOauth.accessToken in {path}. Run `claude login`.")
    return OAuthToken(token, oauth.get("expiresAt"), oauth.get("subscriptionType"))


def upsert_env_var(env_path: Path, key: str, value: str) -> None:
    """Set KEY=value in a .env file, keeping every other line, and restrict it to the owner."""
    lines = env_path.read_text().splitlines() if env_path.exists() else []
    new_line = f"{key}={value}"
    for i, line in enumerate(lines):
        if line.split("=", 1)[0].strip() == key:
            lines[i] = new_line
            break
    else:
        lines.append(new_line)
    env_path.touch(mode=0o600)
    env_path.chmod(0o600)  # before the secret is written, not after
    env_path.write_text("\n".join(lines) + "\n")


def sync_token(env_path: Path, credentials_path: Path | None = None) -> str:
    """Write the token to env_path. Returns a one-line status that is safe to print."""
    token = read_oauth_token(credentials_path)
    upsert_env_var(env_path, TOKEN_VAR, token.access_token)
    status = f"{TOKEN_VAR} written to {env_path} ({mask(token.access_token)}, plan: {token.subscription or 'unknown'})"
    if token.expired:
        status += ". It has expired: run any `claude` command to refresh it, then sync again"
    return status


AWAITDECISION_VAR = "AWAITDECISION_TOKEN"


def default_awaitdecision_token_path() -> Path:
    """Where the installed AwaitDecision service keeps its token (the app's data folder on Linux)."""
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "awaitdecision-mcp" / "mcp-token"


def sync_awaitdecision_token(env_path: Path, token_path: Path | None = None) -> str:
    """Copy the AwaitDecision MCP bearer token into env_path. Returns a status that is safe to print."""
    token_path = token_path or default_awaitdecision_token_path()
    try:
        token = token_path.read_text().strip()
    except OSError as exc:
        raise CredentialsError(
            f"Cannot read {token_path}: {exc.strerror}. Start AwaitDecision once, or pass --token-file."
        ) from exc
    if not token:
        raise CredentialsError(f"{token_path} is empty.")
    upsert_env_var(env_path, AWAITDECISION_VAR, token)
    return f"{AWAITDECISION_VAR} written to {env_path} ({mask(token)}, from {token_path})"
