"""Permissions: modes, allow and deny lists, and a callback for decisions that need a human.

Order of checks in Claude Code: hooks, deny rules, allow rules, permission mode, then
can_use_tool. This module builds the last step.
"""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny

from claude_lab.agent_sdk.policy import dangerous_bash_reason, is_secret_path, is_within
from claude_lab.approvals import Approvals

READ_ONLY_TOOLS = ("Read", "Glob", "Grep")
WRITE_TOOLS = ("Edit", "Write", "NotebookEdit")


@dataclass
class PermissionPolicy:
    workspace: Path
    auto_allow: tuple[str, ...] = READ_ONLY_TOOLS
    approvals: Approvals = field(default_factory=Approvals)  # the mode and the human
    decisions: list[tuple[str, str]] = field(default_factory=list)  # (tool, allow/deny) for review

    async def decide(
        self, tool: str, args: dict[str, Any], context: Any = None
    ) -> PermissionResultAllow | PermissionResultDeny:
        result = await self._decide(tool, args)
        self.decisions.append((tool, result.behavior))
        return result

    def _in_workspace(self, tool: str, path: str | None, args: dict[str, Any]) -> bool:
        """Whether a call stays in the workspace. A read elsewhere is not free: the user is asked."""
        places = [path, args.get("pattern") if tool == "Glob" else None]
        return all(is_within(self.workspace / Path(p).expanduser(), self.workspace) for p in places if p)

    async def _decide(self, tool: str, args: dict[str, Any]):
        path = args.get("file_path") or args.get("notebook_path") or args.get("path")
        if path and is_secret_path(path):
            return PermissionResultDeny(message="Secrets files are off limits.")
        if tool in WRITE_TOOLS and path and not is_within(path, self.workspace):
            return PermissionResultDeny(message=f"Writes are limited to {self.workspace}.")
        if tool == "Bash" and (reason := dangerous_bash_reason(args.get("command", ""))):
            return PermissionResultDeny(message=f"Blocked: {reason}.")
        if tool in self.auto_allow and self._in_workspace(tool, path, args):
            return PermissionResultAllow()
        # In a thread: the question blocks, and the event loop has to keep serving the Claude Code process.
        reason = await asyncio.to_thread(self.approvals.refusal, tool, args, is_edit=tool in WRITE_TOOLS)
        return PermissionResultDeny(message=reason) if reason else PermissionResultAllow()


def make_can_use_tool(policy: PermissionPolicy):
    return policy.decide
