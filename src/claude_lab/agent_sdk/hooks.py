"""Hooks: your code runs at fixed points of the agent loop and can block, log or add context."""

import time
from dataclasses import dataclass, field
from typing import Any

from claude_agent_sdk import HookMatcher

from claude_lab.agent_sdk.policy import dangerous_bash_reason, glob_hits_secrets, is_secret_path
from claude_lab.common.safety import redact


def _deny(reason: str) -> dict[str, Any]:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


async def guard_tools(input_data: dict[str, Any], tool_use_id: str | None, context: Any) -> dict[str, Any]:
    """PreToolUse: refuse dangerous shell commands and any access to secrets files."""
    tool, args = input_data.get("tool_name", ""), input_data.get("tool_input", {})
    if tool == "Bash" and (reason := dangerous_bash_reason(args.get("command", ""))):
        return _deny(f"Blocked: {reason}.")
    if any(is_secret_path(args.get(key) or "") for key in ("file_path", "notebook_path", "path")):
        return _deny("Blocked: secrets file.")
    if tool == "Grep" and glob_hits_secrets(args.get("glob") or ""):
        return _deny("Blocked: this glob includes secrets files. Use a narrower one, such as *.py.")
    return {}


@dataclass
class AuditLog:
    """PostToolUse: a record of every tool the agent used. Inputs are redacted before they are stored."""

    entries: list[dict[str, Any]] = field(default_factory=list)

    async def record(self, input_data: dict[str, Any], tool_use_id: str | None, context: Any) -> dict[str, Any]:
        self.entries.append(
            {
                "time": time.time(),
                "tool": input_data.get("tool_name"),
                "input": redact(str(input_data.get("tool_input", {})))[:300],
            }
        )
        return {}

    @property
    def tools(self) -> list[str]:
        return [e["tool"] for e in self.entries]


def default_hooks(audit: AuditLog | None = None) -> dict[str, list[HookMatcher]]:
    hooks: dict[str, list[HookMatcher]] = {"PreToolUse": [HookMatcher(matcher=None, hooks=[guard_tools])]}
    if audit:
        hooks["PostToolUse"] = [HookMatcher(matcher=None, hooks=[audit.record])]
    return hooks
