"""Permissions: modes, allow and deny lists, and a callback for decisions that need a human.

Order of checks in Claude Code: hooks, deny rules, allow rules, permission mode, then
can_use_tool. This module builds the last step.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny

from claude_lab.agent_sdk.policy import dangerous_bash_reason, is_secret_path, is_within

READ_ONLY_TOOLS = ("Read", "Glob", "Grep")
WRITE_TOOLS = ("Edit", "Write")

Approver = Callable[[str, dict[str, Any]], Awaitable[bool]]


@dataclass
class PermissionPolicy:
    workspace: Path
    auto_allow: tuple[str, ...] = READ_ONLY_TOOLS
    approver: Approver | None = None  # a human; None means everything needing approval is denied
    decisions: list[tuple[str, str]] = field(default_factory=list)  # (tool, allow/deny) for review

    async def decide(
        self, tool: str, args: dict[str, Any], context: Any = None
    ) -> PermissionResultAllow | PermissionResultDeny:
        result = await self._decide(tool, args)
        self.decisions.append((tool, result.behavior))
        return result

    async def _decide(self, tool: str, args: dict[str, Any]):
        path = args.get("file_path") or args.get("path")
        if path and is_secret_path(path):
            return PermissionResultDeny(message="Secrets files are off limits.")
        if tool in WRITE_TOOLS and path and not is_within(path, self.workspace):
            return PermissionResultDeny(message=f"Writes are limited to {self.workspace}.")
        if tool == "Bash" and (reason := dangerous_bash_reason(args.get("command", ""))):
            return PermissionResultDeny(message=f"Blocked: {reason}.")
        if tool in self.auto_allow:
            return PermissionResultAllow()
        if self.approver and await self.approver(tool, args):
            return PermissionResultAllow()
        return PermissionResultDeny(message=f"{tool} was not approved.")


def make_can_use_tool(policy: PermissionPolicy):
    return policy.decide
