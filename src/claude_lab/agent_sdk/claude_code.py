"""Make an SDK run behave like the `claude` command.

A bare SDK run is not Claude Code: it has a minimal system prompt and nobody to answer a permission question.
Three things close the gap: the claude_code prompt, the user's own settings and login, and a prompt on the
terminal for permissions, questions from Claude and plans. engine.py has the rest: what needs its own screen.
"""

import asyncio
import contextlib
import json
import os
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny
from claude_agent_sdk.types import PermissionMode, PermissionUpdate, ToolPermissionContext

from claude_lab.agent_sdk.engine import own_settings, settings_argument
from claude_lab.agent_sdk.options import AgentConfig
from claude_lab.credentials import default_credentials_path
from claude_lab.errors import LabError

NO = "no"
OTHER = "other"
Result = PermissionResultAllow | PermissionResultDeny


def claude_code_config(**changes: Any) -> AgentConfig:
    """No limits, extra tools or extra rules: what applies is what the user configured for Claude Code."""
    defaults: dict[str, Any] = {
        "like_claude_code": True,
        "system_prompt": {"type": "preset", "preset": "claude_code"},
        "setting_sources": None,  # user, project and local, with their CLAUDE.md, hooks, skills and MCP servers
        "permission_mode": None,  # the default mode from those settings
        "model": None,
        "max_turns": None,
        "max_budget_usd": None,
        "checkpoints": True,  # for /rewind
    }
    return AgentConfig(**(defaults | changes))


def _user_settings_file() -> Path:
    return default_credentials_path().with_name("settings.json")


def _settings_in(file: Path) -> dict[str, Any]:
    try:
        found = json.loads(file.read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def user_settings() -> dict[str, Any]:
    """~/.claude/settings.json. What is in force, from all files, is Conversation.settings, once one is open."""
    return _settings_in(_user_settings_file())


# Left out of a lean chat: 5,500 tokens in every prompt, for /loop, /workflows, /code-review and messages to other
# sessions. Its settings leave out the claude.ai connectors too, such as Figma or Google Drive, and describe only the
# skills that are used most: of the others Claude sees the name.
LEAN_SKILLS_CHARS = "12000"
LEAN_WITHOUT = ["Workflow", "ScheduleWakeup", "ReportFindings", "ShareOnboardingGuide", "ListAgents"]


TOOL_SEARCH = "ENABLE_TOOL_SEARCH"


def _tool_search() -> str:
    """Its value for a session in this folder: the folder's settings count before the user's, those before the shell."""
    files = [Path(".claude") / "settings.local.json", Path(".claude") / "settings.json", _user_settings_file()]
    values = [(_settings_in(file).get("env") or {}).get(TOOL_SEARCH) for file in files]
    return str(next(filter(None, values), None) or os.environ.get(TOOL_SEARCH, ""))


def session_settings(given: str | None, *, lean: bool = False) -> str:
    """The value of --settings: what the user passed with it, and tool definitions only on demand.

    With "auto", Claude Code sends them all until the connected servers have enough of them. A message that is sent
    before that carries up to 50,000 tokens more, and the cached prompt is lost when they disappear.
    """
    settings = own_settings(given)
    env = settings.setdefault("env", {})
    if str(env.get(TOOL_SEARCH) or _tool_search()).startswith("auto"):
        env[TOOL_SEARCH] = "true"
    if lean:
        settings.setdefault("disableClaudeAiConnectors", True)
        env.setdefault("SLASH_COMMAND_TOOL_CHAR_BUDGET", LEAN_SKILLS_CHARS)
    return settings_argument(settings, given)


def _state_file() -> Path:
    return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home()) / ".claude.json"


def is_trusted(folder: Path) -> bool:
    """Did the user accept this folder, or one above it, in Claude Code? Its hooks run as soon as a session starts."""
    try:
        projects = json.loads(_state_file().read_text())["projects"]
        return any(projects.get(str(p), {}).get("hasTrustDialogAccepted") for p in (folder, *folder.parents))
    except (OSError, ValueError, KeyError, AttributeError):
        return False


def trust(folder: Path) -> None:
    """Save the answer where Claude Code keeps it. Without it, it ignores the permission rules of the project."""
    file, lock = _state_file().resolve(), Path(f"{_state_file()}.lock")
    for _ in range(50):  # Claude Code locks the file with a folder of this name
        with contextlib.suppress(FileExistsError):
            lock.mkdir()
            break
        time.sleep(0.1)
    else:
        raise LabError(f"{lock} is in use by Claude Code. Try again, or delete it if nothing is running")
    try:
        state = json.loads(file.read_text()) if file.exists() else {}
        state.setdefault("projects", {}).setdefault(str(folder), {})["hasTrustDialogAccepted"] = True
        new = file.with_name(f"{file.name}.tmp.{os.getpid()}")
        new.touch(mode=0o600)
        new.write_text(json.dumps(state, indent=2, ensure_ascii=False))
        new.replace(file)
    finally:
        lock.rmdir()


def always_label(updates: list[PermissionUpdate]) -> str:
    """What "don't ask again" would mean, in words. The rules are Claude Code's suggestion."""
    parts = []
    for u in updates:
        if u.type == "setMode":
            parts.append("allow all edits in this session" if u.mode == "acceptEdits" else f"switch to {u.mode} mode")
        elif u.type == "addDirectories":
            parts.append(f"allow access to {', '.join(u.directories or [])}")
        elif u.type == "addRules":
            rules = ", ".join(
                f"{r.tool_name}({r.rule_content})" if r.rule_content else r.tool_name for r in u.rules or []
            )
            where = "in this session" if u.destination in (None, "session") else "in this project"
            parts.append(f"don't ask again {where} for {rules}")
    return "Yes, and " + " and ".join(parts)


@dataclass
class PermissionPrompt:
    """The can_use_tool callback. It is only called for what the rules and the mode leave open."""

    pick: Callable[[str, list[tuple[Any, str]], Any], Any]  # None when cancelled with Esc
    write: Callable[[str], str]  # a line of text from the user, "" when cancelled
    show: Callable[[str, dict[str, Any]], None]
    paused: Callable[[], AbstractContextManager[None]]
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def decide(self, tool: str, args: dict[str, Any], context: ToolPermissionContext) -> Result:
        ask = {"AskUserQuestion": self._questions, "ExitPlanMode": self._plan}.get(tool)
        async with self._lock:  # parallel calls ask one at a time
            with self.paused():
                if ask:
                    return await asyncio.to_thread(ask, args)
                return await asyncio.to_thread(self._permission, tool, args, context)

    def _refuse(self, question: str) -> PermissionResultDeny:
        """A reason goes to Claude, which then goes on with it. Without one the turn stops."""
        if reason := self.write(question).strip():
            return PermissionResultDeny(message=f"The user said no, and wants this instead: {reason}")
        return PermissionResultDeny(message="The user said no. Stop and wait for their next message.", interrupt=True)

    def _permission(self, tool: str, args: dict[str, Any], context: ToolPermissionContext) -> Result:
        self.show(tool, args)
        # When auto mode could not check the call, an allow covers this one call only.
        always = [] if context.auto_mode_unchecked else context.suggestions
        options: list[tuple[Any, str]] = [("yes", "Yes")]
        options += [("always", always_label(always))] if always else []
        options += [(NO, "No, and tell Claude what to do differently")]
        title = context.title or f"Allow {context.display_name or tool}?"
        if context.decision_reason:
            title = f"{context.decision_reason}\n{title}"
        match self.pick(title, options, "yes"):
            case "yes":
                return PermissionResultAllow(updated_input=args)
            case "always":
                return PermissionResultAllow(updated_input=args, updated_permissions=always)
            case "no":
                return self._refuse("What should Claude do instead? (Enter to stop) ")
        return PermissionResultDeny(message="The user said no. Stop and wait for their next message.", interrupt=True)

    def _questions(self, args: dict[str, Any]) -> Result:
        answers: dict[str, Any] = {}
        for q in args["questions"]:
            options = [(o["label"], f"{o['label']}: {o.get('description', '')}".rstrip(": ")) for o in q["options"]]
            title = f"{q.get('header', '')}: {q['question']}".lstrip(": ")
            answer: Any
            if q.get("multiSelect"):
                listed = "\n".join(f"  {n}. {text}" for n, (_, text) in enumerate(options, 1))
                typed = self.write(f"{title}\n{listed}\nNumbers with commas, or your own answer: ").strip()
                words = [w.strip() for w in typed.split(",")]
                if all(w.isdigit() and 1 <= int(w) <= len(options) for w in words):
                    answer = [options[int(w) - 1][0] for w in words]
                else:
                    answer = typed
            else:
                answer = self.pick(title, [*options, (OTHER, "Type something else")], options[0][0])
                if answer == OTHER:
                    answer = self.write("Your answer: ").strip()
            if not answer:
                return PermissionResultDeny(message="The user did not answer. Stop and wait.", interrupt=True)
            answers[q["question"]] = answer
        return PermissionResultAllow(updated_input={**args, "answers": answers})

    def _plan(self, args: dict[str, Any]) -> Result:
        self.show("Plan", args)
        options = [
            ("acceptEdits", "Yes, and accept the edits without asking"),
            ("default", "Yes, and ask me about each edit"),
            (NO, "No, keep planning"),
        ]
        mode: PermissionMode | str | None = self.pick("Go ahead with this plan?", options, "acceptEdits")
        if mode in ("acceptEdits", "default"):
            change = PermissionUpdate(type="setMode", mode=mode, destination="session")
            return PermissionResultAllow(updated_input=args, updated_permissions=[change])
        return self._refuse("What should change in the plan? (Enter to stop) ")
