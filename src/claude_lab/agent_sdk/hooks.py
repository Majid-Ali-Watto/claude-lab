"""Hooks: your code runs at fixed points of the agent loop and can block, log or add context."""

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claude_agent_sdk import HookMatcher

from claude_lab.agent_sdk.policy import blocked_reason
from claude_lab.common.safety import redact


def _deny(reason: str) -> dict[str, Any]:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


async def guard_tools(input_data: Any, tool_use_id: str | None, context: Any) -> Any:
    """PreToolUse: refuse dangerous shell commands and any access to secrets files."""
    tool, args = input_data.get("tool_name", ""), input_data.get("tool_input", {})
    reason = blocked_reason(tool, args)
    return _deny(reason) if reason else {}


@dataclass
class AuditLog:
    """PostToolUse: a record of every tool the agent used. Inputs are redacted before they are stored.

    With a path every entry is also appended to that file as a line of JSON, readable by the owner only.
    """

    path: Path | None = None
    entries: list[dict[str, Any]] = field(default_factory=list)

    async def record(self, input_data: Any, tool_use_id: str | None, context: Any) -> Any:
        entry = {
            "time": time.time(),
            "session": input_data.get("session_id"),
            "tool": input_data.get("tool_name"),
            "input": redact(str(input_data.get("tool_input", {})))[:300],
        }
        self.entries.append(entry)
        if self.path:
            with os.fdopen(os.open(self.path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600), "a") as f:
                f.write(json.dumps(entry) + "\n")
        return {}

    @property
    def tools(self) -> list[str]:
        return [e["tool"] for e in self.entries]


# Only as the command itself: `cat pytest.ini` or `pip install pytest` is not a test run.
_CHECK_COMMAND = re.compile(
    r"(^|[;&|]\s*|\buv run\s+(-\S+\s+)*|\bpython3?\s+-m\s+|\bnpx\s+)"
    r"(pytest|vitest|jest|unittest|(make|npm|pnpm|yarn|cargo|go|(\./)?gradlew?|mvn)\s+(-\S+\s+|run\s+)*(test|check))\b"
)


@dataclass
class RequireTests:
    """PostToolUse and Stop: an agent that changed a file has to run the tests before it may finish.

    A sentence in the prompt is a request that a long run forgets; this always happens. It asks once: with
    stop_hook_active set the agent was already sent back, and blocking again could go on for ever.
    """

    untested: bool = False

    async def watch(self, input_data: Any, tool_use_id: str | None, context: Any) -> Any:
        tool = input_data.get("tool_name")
        if tool in ("Edit", "Write", "NotebookEdit"):
            self.untested = True
        elif tool == "Bash" and _CHECK_COMMAND.search(input_data.get("tool_input", {}).get("command", "")):
            self.untested = False
        return {}

    async def before_stop(self, input_data: Any, tool_use_id: str | None, context: Any) -> Any:
        if not self.untested or input_data.get("stop_hook_active"):
            return {}
        return {
            "decision": "block",
            "reason": "You changed files after the last test run. Run the tests and fix what fails. "
            "If you cannot run them, say so in your answer.",
        }

    def add_to(self, hooks: dict[str, list[HookMatcher]]) -> dict[str, list[HookMatcher]]:
        after = [*hooks.get("PostToolUse", []), HookMatcher(matcher=None, hooks=[self.watch])]
        return {**hooks, "PostToolUse": after, "Stop": [HookMatcher(matcher=None, hooks=[self.before_stop])]}


def default_hooks(audit: AuditLog | None = None) -> dict[str, list[HookMatcher]]:
    hooks: dict[str, list[HookMatcher]] = {"PreToolUse": [HookMatcher(matcher=None, hooks=[guard_tools])]}
    if audit is not None:
        hooks["PostToolUse"] = [HookMatcher(matcher=None, hooks=[audit.record])]
    return hooks
