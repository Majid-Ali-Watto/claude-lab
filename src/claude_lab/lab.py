"""The lab's demos as slash commands inside a chat."""

import os
import signal
import subprocess
import sys
from typing import NamedTuple

from claude_lab.approvals import SAME_AS
from claude_lab.config import Feature
from claude_lab.ui import ChatStatus


class Command(NamedTuple):
    argv: tuple[str, ...]
    about: str
    feature: Feature | None = None
    takes: str = ""  # what has to follow the command


_SDK, _API = Feature.SDK, Feature.MESSAGES_API
COMMANDS = {
    "/agent-chat": Command(("sdk", "chat"), "a new agent chat (/exit comes back)", _SDK),
    "/api-chat": Command(("messages", "chat"), "a Messages API chat with tools (/exit comes back)", _API),
    "/subagents": Command(("sdk", "subagents"), "delegate to subagents", _SDK, "TASK"),
    "/decisions": Command(("sdk", "decisions"), "search decisions (AwaitDecision)", _SDK, "QUESTION"),
    "/workflow": Command(("sdk", "workflow"), "plan, approve, execute, review", _SDK, "GOAL"),
    "/stream": Command(("messages", "stream"), "stream a reply", _API, "QUESTION"),
    "/extract": Command(("messages", "extract"), "extract a ticket as JSON", _API, "TEXT"),
    "/tools": Command(("messages", "tools"), "tool-use loop", _API, "QUESTION"),
    "/cache": Command(("messages", "cache"), "prompt caching demo", _API, "TEXT"),
    "/web": Command(("messages", "web"), "answer from the web, with sources", _API, "QUESTION"),
    "/remember": Command(("messages", "remember"), "notes kept between sessions", _API, "MESSAGE"),
    "/info": Command(("info",), "show settings"),
    "/evals": Command(("evals",), "run the smoke evals"),
    "/traces": Command(("traces",), "diagnose the broken sample runs"),
    "/sync-token": Command(("sync-token",), "save the Claude login token in the settings file"),
    "/sync-awaitdecision-token": Command(("sync-awaitdecision-token",), "save the AwaitDecision token"),
}
ABOUT = {name: f"{c.about}: {name} {c.takes}" if c.takes else c.about for name, c in COMMANDS.items()}


def command_line(name: str, text: str, status: ChatStatus) -> list[str]:
    """The `claude-lab` arguments for a slash command, keeping the chat's model and mode."""
    command = COMMANDS[name]
    argv = list(command.argv)
    if command.feature:
        if status.model.startswith("claude-") and "[" not in status.model:
            argv += ["--model", status.model]
        if status.permission_mode:
            mode = {theirs: ours for ours, theirs in SAME_AS.items()}.get(status.permission_mode)
        else:
            mode = status.approvals.mode
        if mode:
            argv += ["--mode", mode]
    return argv + (["--", text] if command.takes else [])


def run_command(name: str, text: str, status: ChatStatus) -> None:
    """Run it in its own process, so that Ctrl-C or a failure there does not end the chat."""
    command = COMMANDS[name]
    if command.takes and not text:
        print(f"usage: {name} {command.takes}")
        return
    env = os.environ | ({"LAB_FEATURE": command.feature.value} if command.feature else {})
    # A handler, not SIG_IGN: the child would inherit "ignore".
    previous = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        argv = [sys.executable, "-P", "-m", "claude_lab", *command_line(name, text, status)]
        subprocess.run(argv, env=env, check=False)
    finally:
        signal.signal(signal.SIGINT, previous)
