"""The Claude Code program inside the Agent SDK: its subcommands, and its own screen for what the lab does not draw.

Only this copy is used, never a `claude` on PATH: that one can be uninstalled, or be a link to this one.
"""

import functools
import hashlib
import json
import os
import shlex
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import claude_agent_sdk
from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient

from claude_lab.agent_sdk.options import KEEP_VERSION, AgentConfig
from claude_lab.errors import AgentRunError, InputError
from claude_lab.ui import run_in_terminal

LOGIN = {"login": ["auth", "login"], "logout": ["auth", "logout"]}
SUBCOMMANDS = {
    *LOGIN,
    *("accept-program", "agents", "attach", "auth", "auto-mode", "doctor", "gateway", "import", "install", "logs"),
    *("kill", "mcp", "plugin", "plugins", "purge", "respawn", "rm", "setup-token", "stop", "ultrareview"),
}

# Slash commands that Claude Code answers only on its own screen.
SCREENS = {
    "/access": "the verification programs your account is in",
    "/artifacts": "your published and shared artifacts",
    "/autofix-pr": "watch the pull request and fix what fails",
    "/background": "go on in the background and leave the chat",
    "/branch": "go on in a copy of this conversation",
    "/bug": "report a bug",
    "/cd": "move this session to another folder",
    "/changelog": "release notes of Claude Code",
    "/chrome": "Claude in Chrome",
    "/config": "the settings of Claude Code",
    "/copy": "copy the last answer, or /copy 2 for the one before",
    "/design": "make a Design artifact",
    "/desktop": "go on in Claude Desktop and leave the chat",
    "/diff": "uncommitted changes",
    "/export": "save this session to a file or the clipboard",
    "/feedback": "send feedback to Anthropic",
    "/fork": "a copy of this conversation works in the background",
    "/hooks": "the hooks in use",
    "/ide": "connect to an editor",
    "/install-github-app": "set up Claude in GitHub Actions",
    "/install-slack-app": "install Claude in Slack",
    "/keybindings": "keyboard shortcuts of Claude Code's own screen",
    "/login": "sign in, or change the account",
    "/logout": "sign out",
    "/mcp": "MCP servers: sign in, turn on and off",
    "/memory": "edit CLAUDE.md and the memory settings",
    "/mobile": "get the mobile app",
    "/permissions": "what may run without asking",
    "/plugin": "install and manage plugins",
    "/powerup": "short lessons about Claude Code",
    "/radio": "music",
    "/rate-limit-options": "what to do at a usage limit",
    "/remote-control": "control this session from a phone or browser",
    "/remote-env": "the environment of cloud agents",
    "/sandbox": "run commands in a sandbox",
    "/scroll-speed": "mouse wheel speed of Claude Code's own screen",
    "/ship": "commit, open a pull request, review and watch it",
    "/skills": "the skills in use",
    "/slides": "make a Slides artifact",
    "/status": "version, account, MCP servers and warnings",
    "/statusline": "the status line of Claude Code's own screen",
    "/steward": "watch the open pull request and fix it",
    "/stickers": "stickers",
    "/subtask": "a subagent that knows this conversation",
    "/teleport": "continue a cloud session here",
    "/terminal-setup": "set up Shift+Enter in the terminal",
    "/theme": "colors of Claude Code's own screen",
    "/tui": "how Claude Code's own screen is drawn",
    "/upgrade": "a bigger plan",
    "/voice": "dictate or talk",
    "/whiteboard": "make a Whiteboard artifact",
    "/workflows": "running and finished workflows",
}
# Of these, the ones about settings. They open beside the session, which goes on and follows the new settings.
BESIDE = {
    *("/access", "/artifacts", "/changelog", "/chrome", "/config", "/diff", "/hooks", "/install-github-app"),
    *("/install-slack-app", "/keybindings", "/mcp", "/memory", "/mobile", "/permissions", "/plugin", "/powerup"),
    *("/radio", "/rate-limit-options", "/remote-env", "/sandbox", "/scroll-speed", "/skills", "/status"),
    *("/statusline", "/stickers", "/terminal-setup", "/theme", "/tui", "/upgrade"),
}
ONLY_BARE = ("/config", "/mcp")  # with a value, such as /config theme=dark, they work without a screen
MOVES_AWAY = ("/background", "/desktop")  # the session goes on elsewhere, so the chat here ends


def engine_path() -> Path:
    path = Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"
    if not path.is_file():
        raise AgentRunError(f"Claude Code is missing from the Agent SDK ({path}). Run `uv sync` again")
    return path


def engine_version() -> str:
    return subprocess.run([engine_path(), "--version"], capture_output=True, text=True, check=False).stdout.strip()


def become_engine(argv: list[str]) -> NoReturn:
    """Turn this process into Claude Code, so that pipes, signals and the exit code are its own."""
    path = engine_path()
    os.execve(path, [str(path), *(LOGIN.get(argv[0], argv[:1]) if argv else []), *argv[1:]], os.environ | KEEP_VERSION)


USED_REQUESTS = (  # those the SDK has no method for: a new Claude Code could drop them
    *("apply_flag_settings", "background_tasks", "get_settings", "get_usage", "rewind_conversation", "rewind_files"),
    "side_question",
)


async def dropped_requests() -> list[str]:
    """The requests of the lab that this Claude Code does not know. Asks without content, so nothing runs or costs."""
    options = ClaudeAgentOptions(setting_sources=[], strict_mcp_config=True, env=dict(KEEP_VERSION))
    dropped = []
    async with ClaudeSDKClient(options) as client:
        for name in USED_REQUESTS:
            try:
                await client._query._send_control_request({"subtype": name, "settings": {}})  # type: ignore[union-attr]
            except Exception as exc:
                if "unsupported" in str(exc).lower():
                    dropped.append(name)
    return dropped


MARK = "# Claude Code from inside claude-lab, for other programs that start `claude`. Written by claude-lab."


def provide_claude(folder: Path) -> str:
    """Write a `claude` command that starts the engine, unless another Claude Code is there. Returns what was done."""
    target = folder / "claude"
    if target.is_file() and MARK.encode() not in target.read_bytes()[:400]:
        return f"{target} is an installed Claude Code and stays. Run `claude-lab link-claude` once it is uninstalled"
    folder.mkdir(parents=True, exist_ok=True)
    settings = " ".join(f"{name}={value}" for name, value in KEEP_VERSION.items())
    new = target.with_name(".claude.new")
    new.write_text(f'#!/bin/sh\n{MARK}\nexport {settings}\nexec {shlex.quote(str(engine_path()))} "$@"\n')
    new.chmod(0o755)
    new.replace(target)
    return f"{target} starts the Claude Code inside claude-lab"


@dataclass(frozen=True)
class Left:
    """Where the user was when they left the screen."""

    session_id: str | None  # None: nothing was said, so there is nothing to continue
    folder: Path


def _flags(config: AgentConfig) -> list[str]:
    named: dict[str, str | None] = {
        "model": config.model,
        "permission-mode": config.permission_mode,
        "effort": config.effort,
        "allowedTools": ",".join(config.allowed_tools),
        "disallowedTools": ",".join(config.disallowed_tools),
        **{name: value for name, value in config.extra_args.items() if name != "settings"},  # merged with ours below
    }
    flags = [part for name, value in named.items() if value for part in (f"--{name}", value)]
    return flags + [part for folder in config.add_dirs for part in ("--add-dir", str(folder))]


def own_settings(given: str | None) -> dict[str, Any]:
    """What the user passed with --settings: JSON, or the path of a file with it."""
    if not given:
        return {}
    text = given if given.lstrip().startswith("{") else Path(given).expanduser().read_text()
    try:
        return dict(json.loads(text))
    except (ValueError, TypeError) as exc:
        raise InputError(f"--settings is not a JSON object: {exc}") from None


@functools.cache
def _private_folder() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix="claude-lab-")  # only for the owner, and removed at the end


def settings_argument(settings: dict[str, Any], given: str | None) -> str:
    """The value for --settings. What came from a file stays in one: other users can read a command line."""
    text = json.dumps(settings)
    if not given or given.lstrip().startswith("{"):
        return text
    file = Path(_private_folder().name) / f"{hashlib.sha256(text.encode()).hexdigest()[:16]}.json"
    file.touch(mode=0o600)
    file.write_text(text)
    return str(file)


def open_beside(command: str, env: Mapping[str, str]) -> None:
    """Claude Code's own screen for a setting, without the session."""
    print(f"Claude Code's own screen for {command}. /exit or Ctrl+D twice goes back to the lab.")
    run_in_terminal([str(engine_path()), command], os.environ | env)


def open_screen(command: str, config: AgentConfig, env: Mapping[str, str]) -> Left:
    """Claude Code's own screen on the session of `config`, until the user leaves it."""
    given = config.extra_args.get("settings")
    settings = own_settings(given)
    with tempfile.TemporaryDirectory(prefix="claude-lab-") as folder:
        report = Path(folder) / "end.json"  # written at each session end (/clear and /resume too); the last one counts
        hook = {"type": "command", "command": f"cat > {shlex.quote(str(report))}"}
        settings.setdefault("hooks", {}).setdefault("SessionEnd", []).append({"hooks": [hook]})
        argv = [str(engine_path()), *_flags(config), "--settings", settings_argument(settings, given)]
        argv += ["--resume", config.resume] if config.resume else []
        print(f"Claude Code's own screen for {command or 'this session'}. /exit or Ctrl+D twice goes back to the lab.")
        run_in_terminal([*argv, *([command] if command else [])], os.environ | env)
        try:
            end = json.loads(report.read_text())
        except (OSError, ValueError):  # it crashed, or hooks are turned off
            return Left(config.resume, Path.cwd())
    return Left(end["session_id"] if Path(end["transcript_path"]).is_file() else None, Path(end["cwd"]))
