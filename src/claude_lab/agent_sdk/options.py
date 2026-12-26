"""One place that turns an AgentConfig into ClaudeAgentOptions, with safe defaults.

Defaults that matter:
  permission_mode "dontAsk"  anything not in allowed_tools is denied, with no prompt (headless-safe)
  isolation                  user settings and user-registered MCP servers are not loaded
  max_turns / max_budget_usd a runaway agent stops by itself
  auth                       the subscription token is passed, the API key is blanked
"""

import shutil
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from claude_agent_sdk import AgentDefinition, ClaudeAgentOptions, HookMatcher
from claude_agent_sdk.types import PermissionMode, SystemPromptPreset

from claude_lab.agent_sdk.mcp_servers import AWAITDECISION
from claude_lab.common.models import DEFAULT_MODEL
from claude_lab.config import Feature, Settings, get_settings
from claude_lab.credentials import AWAITDECISION_VAR, default_credentials_path


@dataclass
class AgentConfig:
    system_prompt: str | SystemPromptPreset | None = None
    allowed_tools: list[str] = field(default_factory=list)
    disallowed_tools: list[str] = field(default_factory=list)
    permission_mode: PermissionMode | None = "dontAsk"
    max_turns: int | None = 8
    max_budget_usd: float | None = 0.50
    model: str | None = DEFAULT_MODEL
    fallback_model: str | None = None
    effort: str | None = None  # low, medium, high, xhigh, max
    agents: dict[str, AgentDefinition] | None = None
    mcp_servers: dict[str, Any] = field(default_factory=dict)
    hooks: dict[str, list[HookMatcher]] | None = None
    can_use_tool: Any = None
    output_format: dict[str, Any] | None = None
    # [] = isolated: ignore ~/.claude (CLAUDE.md, hooks, MCP servers). ["project"] loads this repo's .claude/.
    # None = everything Claude Code itself loads.
    setting_sources: list[str] | None = field(default_factory=list)
    skills: list[str] | Literal["all"] | None = None
    cwd: Path | None = None
    resume: str | None = None
    continue_last: bool = False  # the newest session of this folder
    fork_session: bool = False
    checkpoints: bool = False  # lets a Conversation rewind files
    partial_messages: bool = False  # "delta" events: the text while it is being written
    like_claude_code: bool = False  # the user's own login, MCP servers and `claude` program: see claude_code.py


def sdk_env(settings: Settings, mcp_servers: Collection[str] = ()) -> dict[str, str]:
    """Environment for the Claude Code process.

    ANTHROPIC_API_KEY is blanked on purpose: if it were set, Claude Code would bill the API
    account instead of using the subscription. A server's token is passed only when that server is used.
    """
    # Subagents would otherwise run in the background: the turn ends first and a chat loses their answer.
    env = {"ANTHROPIC_API_KEY": "", "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1"}
    if settings.sdk_token:
        env["CLAUDE_CODE_OAUTH_TOKEN"] = settings.sdk_token
    if AWAITDECISION in mcp_servers and settings.awaitdecision_token:
        env[AWAITDECISION_VAR] = settings.awaitdecision_token.get_secret_value()
    return env


def claude_code_env(settings: Settings) -> dict[str, str]:
    """Claude Code's own login, which it renews by itself. The copy in .env expires, so it is only the reserve."""
    has_login = default_credentials_path().exists()
    return {"ANTHROPIC_API_KEY": "", "CLAUDE_CODE_OAUTH_TOKEN": "" if has_login else settings.sdk_token}


def build_options(config: AgentConfig, settings: Settings | None = None) -> ClaudeAgentOptions:
    settings = settings or get_settings()
    settings.require(Feature.SDK)
    return ClaudeAgentOptions(
        system_prompt=config.system_prompt,
        allowed_tools=config.allowed_tools,
        disallowed_tools=config.disallowed_tools,
        permission_mode=config.permission_mode,
        max_turns=config.max_turns,
        max_budget_usd=config.max_budget_usd,
        model=config.model,
        fallback_model=config.fallback_model,
        effort=config.effort,  # type: ignore[arg-type]
        agents=config.agents,
        mcp_servers=config.mcp_servers,
        # only the servers in this config, not the ones registered in ~/.claude.json
        strict_mcp_config=not config.like_claude_code,
        cli_path=shutil.which("claude") if config.like_claude_code else None,  # None: the one inside the SDK
        hooks=config.hooks,  # type: ignore[arg-type]
        can_use_tool=config.can_use_tool,
        output_format=config.output_format,
        setting_sources=config.setting_sources,  # type: ignore[arg-type]
        skills=config.skills,
        cwd=config.cwd,
        resume=config.resume,
        continue_conversation=config.continue_last,
        fork_session=config.fork_session,
        enable_file_checkpointing=config.checkpoints,
        include_partial_messages=config.partial_messages,
        env=claude_code_env(settings) if config.like_claude_code else sdk_env(settings, config.mcp_servers),
    )
